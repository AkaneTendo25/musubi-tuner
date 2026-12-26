"""Resume learning rates independently of the optimizer and data cursor."""

from bisect import bisect_right
from copy import deepcopy
import json

from torch.optim.lr_scheduler import LambdaLR, OneCycleLR, SequentialLR

from musubi_tuner.modules.lr_schedulers import RexLR


def _rex_bounds(scheduler):
    if isinstance(scheduler, RexLR):
        yield scheduler, scheduler.max_lr, scheduler.min_lr
    elif isinstance(scheduler, SequentialLR):
        for child in scheduler._schedulers:
            yield from _rex_bounds(child)


def _rebase(scheduler, bases, previous, current):
    """Refresh at the saved position without stepping a recursive schedule twice."""
    if hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = list(bases)
    if isinstance(scheduler, SequentialLR):
        active = bisect_right(scheduler._milestones, scheduler.last_epoch)
        for index, child in enumerate(scheduler._schedulers):
            rates = _rebase(child, bases, previous, current)
            if index == active:
                result = rates
    elif isinstance(scheduler, RexLR):
        result = scheduler.get_lr()
    elif isinstance(scheduler, LambdaLR):
        result = [base * fn(scheduler.last_epoch) for base, fn in zip(bases, scheduler.lr_lambdas, strict=True)]
    elif hasattr(scheduler, "_get_closed_form_lr"):
        result = scheduler._get_closed_form_lr()
    elif isinstance(scheduler, OneCycleLR):
        # OneCycle reads its endpoints from the param groups and also sets momentum.
        from torch.optim.lr_scheduler import _enable_get_lr_call

        with _enable_get_lr_call(scheduler):
            result = scheduler.get_lr()
    else:
        # Chainable/custom schedules may compute get_lr() from the current LR.
        # Preserve their saved multiplier instead of applying another decay.
        result = []
        for base, old, lr in zip(bases, previous, current, strict=True):
            if not old and base:
                raise ValueError("Cannot infer schedule multiplier from a zero base LR. Use --resume_lr_policy new_phase")
            result.append(base * lr / old if old else 0.0)
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = list(result)
    return result


def load_with_lr_policy(accelerator, directory, policy):
    # Use the same prepared objects Accelerate restores, including dense training
    # where the transformer itself is handled by custom state hooks.
    optimizers = getattr(accelerator, "_optimizers", ())
    schedulers = getattr(accelerator, "_schedulers", ())
    optimizer = optimizers[0] if optimizers else None
    wrapped = schedulers[0] if schedulers else None
    if policy == "exact":
        accelerator.load_state(directory)
        return optimizer, wrapped
    if policy not in ("override_lr", "new_phase"):
        raise ValueError(f"Unknown --resume_lr_policy {policy!r}")
    if len(optimizers) != 1 or len(schedulers) > 1:
        raise ValueError("--resume_lr_policy requires one optimizer and at most one scheduler")

    raw = getattr(optimizer, "optimizer", optimizer)
    scheduler = getattr(wrapped, "scheduler", wrapped)
    # Scheduler construction may already have applied step zero (e.g. zero
    # warmup LR). Preserve that value separately from the CLI base rate.
    fields = ("lr", "initial_lr", "max_lr", "min_lr", "base_momentum", "max_momentum")
    momentum = [{k: g[k] for k in ("momentum", "betas") if k in g} for g in raw.param_groups]
    fresh = [deepcopy({k: g[k] for k in fields if k in g}) for g in raw.param_groups]
    bases = [g.get("initial_lr", g["lr"]) for g in fresh]
    bounds = list(_rex_bounds(scheduler)) if policy == "override_lr" else []
    if policy == "new_phase" and wrapped is not None:
        # Accelerate loads every registered scheduler by position. Exclude the
        # fresh one during restore: even load_state_dict followed by a reset
        # can retain foreign fields or fail across scheduler classes.
        schedulers.pop()
        try:
            accelerator.load_state(directory)
        finally:
            schedulers.append(wrapped)
    else:
        accelerator.load_state(directory)

    groups = raw.param_groups
    current = [g["lr"] for g in groups]
    previous = getattr(scheduler, "base_lrs", [g.get("initial_lr", g["lr"]) for g in groups])
    for group, values, base, settings in zip(groups, fresh, bases, momentum, strict=True):
        if policy == "new_phase" and ("max_momentum" in group or "max_momentum" in values):
            group.update(settings)
        for key in fields:
            group.pop(key, None)
        group.update(values, initial_lr=base)
    if policy == "override_lr" and scheduler is not None:
        for rex, maximum, minimum in bounds:
            rex.max_lr, rex.min_lr = maximum, minimum
        rates = _rebase(scheduler, bases, previous, current)
        for group, lr in zip(groups, rates, strict=True):
            group["lr"] = lr
    return optimizer, wrapped


def log_resume_lrs(logger, event, policy, optimizer, scheduler, labels=None):
    raw = getattr(optimizer, "optimizer", optimizer)
    schedule = getattr(scheduler, "scheduler", scheduler)
    last_epoch = getattr(schedule, "last_epoch", None)
    while isinstance(schedule, SequentialLR):
        active = bisect_right(schedule._milestones, schedule.last_epoch)
        schedule = schedule._schedulers[active]
    groups = []
    for index, group in enumerate(raw.param_groups):
        label = next((group[k] for k in ("name", "label", "rule", "group_name") if k in group), None)
        groups.append(
            {
                "index": index,
                "label": label or (labels[index] if labels and index < len(labels) else None),
                "params": sum(p.numel() for p in group["params"]),
                "lr": group["lr"],
                "initial_lr": group.get("initial_lr"),
            }
        )
    logger.info(
        "resume_lr %s",
        json.dumps(
            {
                "event": event,
                "resume_lr_policy": policy,
                "groups": groups,
                "base_lrs": getattr(schedule, "base_lrs", None),
                "last_epoch": last_epoch,
            },
            default=str,
        ),
    )
