import argparse
import os
import zlib
from typing import Callable, Optional, Union

import torch
from tqdm import tqdm

from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
import accelerate

from musubi_tuner.dataset.image_video_dataset import (
    ARCHITECTURE_HUNYUAN_VIDEO,
    FASTER_CACHE_PROBE_SAMPLES,
    BaseDataset,
    ItemInfo,
    save_text_encoder_output_cache,
    verify_faster_cache_plan,
)
from musubi_tuner.hunyuan_model import text_encoder as text_encoder_module
from musubi_tuner.hunyuan_model.text_encoder import TextEncoder

import logging

from musubi_tuner.utils.model_utils import str_to_dtype

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def encode_prompt(text_encoder: TextEncoder, prompt: Union[str, list[str]]):
    data_type = "video"  # video only, image is not supported
    text_inputs = text_encoder.text2tokens(prompt, data_type=data_type)

    with torch.no_grad():
        prompt_outputs = text_encoder.encode(text_inputs, data_type=data_type)

    return prompt_outputs.hidden_state, prompt_outputs.attention_mask


def encode_and_save_batch(
    text_encoder: TextEncoder, batch: list[ItemInfo], is_llm: bool, accelerator: Optional[accelerate.Accelerator]
):
    prompts = [item.caption for item in batch]
    # print(prompts)

    # encode prompt
    if accelerator is not None:
        with accelerator.autocast():
            prompt_embeds, prompt_mask = encode_prompt(text_encoder, prompts)
    else:
        prompt_embeds, prompt_mask = encode_prompt(text_encoder, prompts)

    # # convert to fp16 if needed
    # if prompt_embeds.dtype == torch.float32 and text_encoder.dtype != torch.float32:
    #     prompt_embeds = prompt_embeds.to(text_encoder.dtype)

    # save prompt cache
    for item, embed, mask in zip(batch, prompt_embeds, prompt_mask):
        save_text_encoder_output_cache(item, embed, mask, is_llm)


def prepare_cache_files_and_paths(datasets: list[BaseDataset]):
    all_cache_files_for_dataset = []  # exisiting cache files
    all_cache_paths_for_dataset = []  # all cache paths in the dataset
    for dataset in datasets:
        all_cache_files = [os.path.normpath(file) for file in dataset.get_all_text_encoder_output_cache_files()]
        all_cache_files = set(all_cache_files)
        all_cache_files_for_dataset.append(all_cache_files)

        all_cache_paths_for_dataset.append(set())
    return all_cache_files_for_dataset, all_cache_paths_for_dataset


def process_text_encoder_batches(
    num_workers: Optional[int],
    skip_existing: bool,
    batch_size: int,
    datasets: list[BaseDataset],
    all_cache_files_for_dataset: list[set],
    all_cache_paths_for_dataset: list[set],
    encode: callable,
    requires_content: Optional[bool] = False,
    existing_cache_valid: Optional[Callable[[ItemInfo, str], bool]] = None,
    faster_check: bool = False,
    faster_check_samples: int = FASTER_CACHE_PROBE_SAMPLES,
    num_shards: int = 1,
    shard_index: int = 0,
):
    """
    Architecture independent processing of text encoder batches.
    """

    num_workers = num_workers if num_workers is not None else max(1, os.cpu_count() - 1)
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError(f"--shard_index must be in [0, {num_shards}), got {shard_index} (num_shards={num_shards})")
    for i, dataset in enumerate(datasets):
        logger.info(f"Encoding dataset [{i}]")
        all_cache_files = all_cache_files_for_dataset[i]
        all_cache_paths = all_cache_paths_for_dataset[i]
        existing_text_cache_paths = set(all_cache_files) if skip_existing and faster_check else None

        def retrieve_batches():
            if not requires_content:
                return dataset.retrieve_text_encoder_output_cache_batches(num_workers)  # return captions only
            return dataset.retrieve_latent_cache_batches(num_workers)  # return captions and images/videos

        def unwrap_batch(batch):
            # Content batches are (key, items); caption-only batches are items.
            items = batch[1] if requires_content else batch
            for item in items:
                if item.text_encoder_output_cache_path is None:
                    item.text_encoder_output_cache_path = dataset.get_text_encoder_output_cache_path(item)
            return items

        if existing_text_cache_paths is not None:
            planner = getattr(dataset, "plan_faster_cache_check", None)
            plan = planner(existing_text_cache_paths, text=True, probe_samples=faster_check_samples) if planner else None
            if plan is None:
                existing_text_cache_paths = None
                logger.info("Faster checking matched no cache names for this dataset; checking every cache")
            else:
                rejection = verify_faster_cache_plan(
                    plan,
                    retrieve_batches,
                    lambda item: item.text_encoder_output_cache_path,
                    existing_text_cache_paths,
                    existing_cache_valid,
                    unwrap_batch=unwrap_batch,
                )
                if rejection is not None:
                    existing_text_cache_paths = None
                    logger.warning("Faster checking disabled: %s", rejection)
                else:
                    plan.install_skip_filter()
                    all_cache_paths.update(plan.matched_paths)
                    logger.info(
                        "Faster checking matched %d existing text cache names after probing %d of them",
                        len(plan.matched_paths),
                        len(plan.probe_item_keys),
                    )

        batches = retrieve_batches()

        for batch in tqdm(batches):
            # update cache files (it's ok if we update it multiple times)
            # Video latent-cache batches do not populate the cache path, unlike
            # caption-only batches and image content batches.
            batch = unwrap_batch(batch)
            all_cache_paths.update([os.path.normpath(item.text_encoder_output_cache_path) for item in batch])

            if num_shards > 1:
                # Retrieval order is executor completion order, not dataset order, so
                # shard assignment keys on the item's cache path — stable across processes.
                batch = [
                    item
                    for item in batch
                    if zlib.crc32(os.path.normpath(item.text_encoder_output_cache_path).encode()) % num_shards == shard_index
                ]
                if len(batch) == 0:
                    continue

            # skip existing cache files
            if skip_existing:
                if existing_text_cache_paths is not None:
                    filtered_batch = [
                        item
                        for item in batch
                        if os.path.normpath(item.text_encoder_output_cache_path) not in existing_text_cache_paths
                    ]
                else:
                    filtered_batch = [
                        item
                        for item in batch
                        if os.path.normpath(item.text_encoder_output_cache_path) not in all_cache_files
                        or (
                            existing_cache_valid is not None and not existing_cache_valid(item, item.text_encoder_output_cache_path)
                        )
                    ]
                # print(f"Filtered {len(batch) - len(filtered_batch)} existing cache files")
                if len(filtered_batch) == 0:
                    continue
                batch = filtered_batch

            bs = batch_size if batch_size is not None else len(batch)
            for i in range(0, len(batch), bs):
                encode_batch = batch[i : i + bs]
                encode(encode_batch)
                if existing_text_cache_paths is not None:
                    existing_text_cache_paths.update(os.path.normpath(item.text_encoder_output_cache_path) for item in encode_batch)


def post_process_cache_files(
    datasets: list[BaseDataset], all_cache_files_for_dataset: list[set], all_cache_paths_for_dataset: list[set], keep_cache: bool
):
    for i, dataset in enumerate(datasets):
        all_cache_files = all_cache_files_for_dataset[i]
        all_cache_paths = all_cache_paths_for_dataset[i]
        for cache_file in all_cache_files:
            if cache_file not in all_cache_paths:
                if keep_cache:
                    logger.info(f"Keep cache file not in the dataset: {cache_file}")
                else:
                    try:
                        os.remove(cache_file)
                    except FileNotFoundError:
                        # Another cache shard may have removed the same stale file.
                        continue
                    logger.info(f"Removed old cache file: {cache_file}")


def main():
    parser = setup_parser_common()
    parser = hv_setup_parser(parser)

    args = parser.parse_args()

    device = args.device if args.device is not None else "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    # Load dataset config
    blueprint_generator = BlueprintGenerator(ConfigSanitizer())
    logger.info(f"Load dataset config from {args.dataset_config}")
    user_config = config_utils.load_user_config(args.dataset_config)
    blueprint = blueprint_generator.generate(user_config, args, architecture=ARCHITECTURE_HUNYUAN_VIDEO)
    train_dataset_group = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group)

    datasets = train_dataset_group.datasets

    # define accelerator for fp8 inference
    accelerator = None
    if args.fp8_llm:
        accelerator = accelerate.Accelerator(mixed_precision="fp16")

    # prepare cache files and paths: all_cache_files_for_dataset = exisiting cache files, all_cache_paths_for_dataset = all cache paths in the dataset
    all_cache_files_for_dataset, all_cache_paths_for_dataset = prepare_cache_files_and_paths(datasets)

    # Load Text Encoder 1
    text_encoder_dtype = torch.float16 if args.text_encoder_dtype is None else str_to_dtype(args.text_encoder_dtype)
    logger.info(f"loading text encoder 1: {args.text_encoder1}")
    text_encoder_1 = text_encoder_module.load_text_encoder_1(args.text_encoder1, device, args.fp8_llm, text_encoder_dtype)
    text_encoder_1.to(device=device)

    # Encode with Text Encoder 1 (LLM)
    logger.info("Encoding with Text Encoder 1")

    def encode_for_text_encoder_1(batch: list[ItemInfo]):
        nonlocal text_encoder_1
        encode_and_save_batch(text_encoder_1, batch, is_llm=True, accelerator=accelerator)

    process_text_encoder_batches(
        args.num_workers,
        args.skip_existing,
        args.batch_size,
        datasets,
        all_cache_files_for_dataset,
        all_cache_paths_for_dataset,
        encode_for_text_encoder_1,
        faster_check=args.faster_check,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    del text_encoder_1

    # Load Text Encoder 2
    logger.info(f"loading text encoder 2: {args.text_encoder2}")
    text_encoder_2 = text_encoder_module.load_text_encoder_2(args.text_encoder2, device, text_encoder_dtype)
    text_encoder_2.to(device=device)

    # Encode with Text Encoder 2
    logger.info("Encoding with Text Encoder 2")

    def encode_for_text_encoder_2(batch: list[ItemInfo]):
        nonlocal text_encoder_2
        encode_and_save_batch(text_encoder_2, batch, is_llm=False, accelerator=None)

    process_text_encoder_batches(
        args.num_workers,
        args.skip_existing,
        args.batch_size,
        datasets,
        all_cache_files_for_dataset,
        all_cache_paths_for_dataset,
        encode_for_text_encoder_2,
        faster_check=args.faster_check,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    del text_encoder_2

    # remove cache files not in dataset
    post_process_cache_files(datasets, all_cache_files_for_dataset, all_cache_paths_for_dataset, args.keep_cache)


def setup_parser_common():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset_config", type=str, required=True, help="path to dataset config .toml file")
    parser.add_argument("--device", type=str, default=None, help="device to use, default is cuda if available")
    parser.add_argument(
        "--batch_size", type=int, default=None, help="batch size, override dataset config if dataset batch size > this"
    )
    parser.add_argument("--num_workers", type=int, default=None, help="number of workers for dataset. default is cpu count-1")
    parser.add_argument("--skip_existing", action="store_true", help="skip existing cache files")
    parser.add_argument(
        "--faster_check",
        action="store_true",
        help="when skipping existing files, recognize caches by name instead of opening every one. A sample of caches is"
        " still validated in full first, and any mismatch falls back to checking every cache",
    )
    parser.add_argument(
        "--faster_check_samples",
        type=int,
        default=8,
        help="number of existing caches validated in full before --faster_check trusts cache names (default 8)",
    )
    parser.add_argument("--keep_cache", action="store_true", help="keep cache files not in dataset")
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="split the dataset into this many shards; run one process per shard index (e.g. one per GPU) to parallelize"
        " cache generation (default 1 = whole dataset)",
    )
    parser.add_argument(
        "--shard_index",
        type=int,
        default=0,
        help="which shard this process encodes; items are assigned by a stable hash of the cache path, so retrieval"
        " order does not matter (default 0)",
    )
    return parser


def hv_setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--text_encoder1", type=str, required=True, help="Text Encoder 1 directory")
    parser.add_argument("--text_encoder2", type=str, required=True, help="Text Encoder 2 directory")
    parser.add_argument("--text_encoder_dtype", type=str, default=None, help="data type for Text Encoder, default is float16")
    parser.add_argument("--fp8_llm", action="store_true", help="use fp8 for Text Encoder 1 (LLM)")
    return parser


if __name__ == "__main__":
    main()
