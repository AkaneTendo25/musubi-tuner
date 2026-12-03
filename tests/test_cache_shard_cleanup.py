import os
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from musubi_tuner import cache_latents, cache_text_encoder_outputs


class CacheDataset:
    def __init__(self, directory, enumeration_barrier=None):
        self.cache_directory = self.latent_cache_directory = str(directory)
        self.enumeration_barrier = enumeration_barrier
        self.items = [
            SimpleNamespace(
                item_key=str(index),
                content=None,
                latent_cache_path=str(directory / f"item_{index}_mmh3.safetensors"),
                text_encoder_output_cache_path=str(directory / f"item_{index}_mmh3_te.safetensors"),
            )
            for index in range(12)
        ]

    def retrieve_latent_cache_batches(self, num_workers):
        yield "bucket", self.items

    def retrieve_text_encoder_output_cache_batches(self, num_workers):
        yield self.items

    def get_all_latent_cache_files(self):
        files = [str(path) for path in Path(self.cache_directory).glob("*_mmh3.safetensors")]
        if self.enumeration_barrier:
            self.enumeration_barrier.wait(timeout=10)
        return files

    def get_all_text_encoder_output_cache_files(self):
        return [str(path) for path in Path(self.cache_directory).glob("*_mmh3_te.safetensors")]


@pytest.mark.parametrize("kind", ["latent", "text"])
def test_concurrent_shards_purge_stale_file_once_and_preserve_outputs(tmp_path, monkeypatch, kind):
    dataset = CacheDataset(tmp_path, Barrier(2) if kind == "latent" else None)
    suffix = "_mmh3.safetensors" if kind == "latent" else "_mmh3_te.safetensors"
    stale = tmp_path / f"stale{suffix}"
    stale.write_bytes(b"stale")
    path_attr = "latent_cache_path" if kind == "latent" else "text_encoder_output_cache_path"
    existing = Path(getattr(dataset.items[0], path_attr))
    existing.write_bytes(b"active")
    text_snapshots = [cache_text_encoder_outputs.prepare_cache_files_and_paths([dataset]) for _ in range(2)]

    real_remove = os.remove
    remove_barrier = Barrier(2)

    def concurrent_remove(path):
        if os.path.normpath(path) == os.path.normpath(stale):
            remove_barrier.wait(timeout=10)
        real_remove(path)

    monkeypatch.setattr(os, "remove", concurrent_remove)

    def encode(batch):
        for item in batch:
            Path(getattr(item, path_attr)).write_bytes(b"active")

    def run_shard(shard_index):
        if kind == "latent":
            args = Namespace(
                num_workers=1, skip_existing=False, keep_cache=False, batch_size=4, num_shards=2, shard_index=shard_index
            )
            cache_latents.encode_datasets([dataset], encode, args)
        else:
            all_files, all_paths = text_snapshots[shard_index]
            cache_text_encoder_outputs.process_text_encoder_batches(
                1, False, 4, [dataset], all_files, all_paths, encode, num_shards=2, shard_index=shard_index
            )
            cache_text_encoder_outputs.post_process_cache_files([dataset], all_files, all_paths, False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_shard, shard_index) for shard_index in range(2)]
        for future in futures:
            future.result(timeout=15)

    assert not stale.exists()
    assert all(Path(getattr(item, path_attr)).read_bytes() == b"active" for item in dataset.items)


@pytest.mark.parametrize("kind", ["latent", "text"])
def test_cache_purge_does_not_hide_other_filesystem_errors(tmp_path, monkeypatch, kind):
    dataset = CacheDataset(tmp_path)
    dataset.items = []
    suffix = "_mmh3.safetensors" if kind == "latent" else "_mmh3_te.safetensors"
    (tmp_path / f"stale{suffix}").write_bytes(b"stale")

    def denied(path):
        raise PermissionError("cache is not writable")

    monkeypatch.setattr(os, "remove", denied)
    with pytest.raises(PermissionError, match="not writable"):
        if kind == "latent":
            args = Namespace(num_workers=1, skip_existing=False, keep_cache=False, batch_size=1)
            cache_latents.encode_datasets([dataset], lambda batch: None, args)
        else:
            all_files, all_paths = cache_text_encoder_outputs.prepare_cache_files_and_paths([dataset])
            cache_text_encoder_outputs.post_process_cache_files([dataset], all_files, all_paths, False)
