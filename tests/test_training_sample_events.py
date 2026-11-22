from argparse import Namespace

import pytest

from musubi_tuner.training.sampling_prompts import SampleEventDeduplicator, should_sample_images


def args(**overrides):
    values = {"sample_at_first": True, "sample_every_n_steps": None, "sample_every_n_epochs": None}
    values.update(overrides)
    return Namespace(**values)


def invoke(events, config, step, epoch, log):
    return events.run(
        config,
        step,
        epoch,
        lambda: log.append(("before", step, epoch)),
        lambda: log.append(("sample", step, epoch)),
        lambda: log.append(("after", step, epoch)),
    )


def test_step_and_epoch_collision_produces_one_sample():
    config = args(sample_every_n_steps=2)
    events, log = SampleEventDeduplicator(), []
    assert invoke(events, config, 0, 0, log)
    assert not invoke(events, config, 1, None, log)
    assert invoke(events, config, 2, None, log)
    assert should_sample_images(config, 2, 1)
    assert not invoke(events, config, 2, 1, log)
    assert log == [
        ("before", 0, 0),
        ("sample", 0, 0),
        ("after", 0, 0),
        ("before", 2, None),
        ("sample", 2, None),
        ("after", 2, None),
    ]


def test_mixed_step_and_epoch_schedules_keep_distinct_steps():
    config = args(sample_every_n_steps=3, sample_every_n_epochs=2)
    events, log = SampleEventDeduplicator(), []
    schedule = [
        (0, 0),
        (1, None),
        (2, None),
        (2, 1),
        (3, None),
        (4, None),
        (4, 2),
        (5, None),
        (6, None),
        (6, 3),
        (7, None),
        (8, None),
        (8, 4),
        (9, None),
    ]
    for step, epoch in schedule:
        invoke(events, config, step, epoch, log)
    assert [(step, epoch) for kind, step, epoch in log if kind == "sample"] == [
        (0, 0),
        (3, None),
        (4, 2),
        (6, None),
        (8, 4),
        (9, None),
    ]


def test_epoch_only_schedule_and_disabled_initial_sample():
    config = args(sample_at_first=False, sample_every_n_epochs=2)
    events, log = SampleEventDeduplicator(), []
    for step, epoch in [(0, 0), (1, None), (2, 1), (4, 2), (6, 3), (8, 4)]:
        invoke(events, config, step, epoch, log)
    assert [(step, epoch) for kind, step, epoch in log if kind == "sample"] == [(4, 2), (8, 4)]


@pytest.mark.parametrize("failure", ["before", "sample", "after"])
def test_failure_does_not_mark_step_and_can_retry_after_cleanup(failure):
    config = args(sample_every_n_steps=2)
    events, log = SampleEventDeduplicator(), []

    def callback(name):
        def run():
            log.append(name)
            if name == failure:
                raise RuntimeError(name)

        return run

    with pytest.raises(RuntimeError, match=failure):
        events.run(config, 2, None, callback("before"), callback("sample"), callback("after"))
    assert log == ({"before": ["before"], "sample": ["before", "sample", "after"], "after": ["before", "sample", "after"]}[failure])
    assert invoke(events, config, 2, 1, log)
    assert not invoke(events, config, 2, None, log)
