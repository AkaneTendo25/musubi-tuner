import argparse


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
