import os
import zlib
from types import SimpleNamespace

import pytest
import torch

from musubi_tuner import minimax_h3_cache_dino_features as dino


@pytest.mark.parametrize("num_shards", [1, 3])
def test_dino_shards_partition_output_paths_and_resume(tmp_path, monkeypatch, num_shards):
    items = []
    for index in range(18):
        latent = tmp_path / f"clip_{index}_mmh3.safetensors"
        latent.write_bytes(b"latent")
        items.append(SimpleNamespace(latent_cache_path=str(latent), content=index))

    class VideoDataset:
        def retrieve_latent_cache_batches(self, num_workers):
            assert num_workers == 1
            yield "bucket", items

    dataset = VideoDataset()
    monkeypatch.setattr(dino, "VideoDataset", VideoDataset)
    monkeypatch.setattr(dino.config_utils, "load_user_config", lambda path: {})
    monkeypatch.setattr(dino, "create_h3_dataset_group", lambda config, args: (SimpleNamespace(datasets=[dataset]), None))
    monkeypatch.setattr(dino, "_load_model", lambda *args: torch.nn.Identity())
    extracted = []

    def extract(model, frames, device, batch_size):
        extracted.append(frames)
        return torch.zeros(1, 1, 1)

    monkeypatch.setattr(dino, "extract_features", extract)
    model_name = "dinov2_vitb14"
    valid_path = dino.dino_cache_path(items[0].latent_cache_path)
    valid_metadata = {
        "dino_model": model_name,
        "preprocess_version": dino._PREPROCESS_VERSION,
        **dino._latent_cache_identity(items[0].latent_cache_path),
    }
    dino._save_features(valid_path, torch.zeros(1, 1, 1), valid_metadata, atomic=False)
    stale_path = dino.dino_cache_path(items[1].latent_cache_path)
    dino._save_features(stale_path, torch.zeros(1, 1, 1), {"dino_model": "old"}, atomic=False)

    def owner(item):
        path = dino.dino_cache_path(item.latent_cache_path)
        return zlib.crc32(os.path.normpath(path).encode()) % num_shards

    common = ["--dataset_config", "unused.toml", "--device", "cpu", "--num_workers", "1", "--atomic_cache_writes"]
    for shard_index in range(num_shards):
        extracted.clear()
        dino.main(common + ["--skip_existing", "--num_shards", str(num_shards), "--shard_index", str(shard_index)])
        assert sorted(extracted) == sorted(item.content for item in items if owner(item) == shard_index and item.content != 0)

    assert all(
        dino._dino_cache_is_current(dino.dino_cache_path(item.latent_cache_path), item.latent_cache_path, model_name)
        for item in items
    )
    items.reverse()
    for shard_index in range(num_shards):
        extracted.clear()
        dino.main(common + ["--skip_existing", "--num_shards", str(num_shards), "--shard_index", str(shard_index)])
        assert extracted == []

    # Without --skip_existing, only the selected shard is refreshed.
    extracted.clear()
    dino.main(common + ["--num_shards", str(num_shards), "--shard_index", "0"])
    assert sorted(extracted) == sorted(item.content for item in items if owner(item) == 0)


@pytest.mark.parametrize(("num_shards", "shard_index"), [(0, 0), (1, -1), (2, 2)])
def test_dino_rejects_invalid_shards_before_loading_config(monkeypatch, num_shards, shard_index):
    def unexpected_load(path):
        pytest.fail("invalid shard reached dataset loading")

    monkeypatch.setattr(dino.config_utils, "load_user_config", unexpected_load)
    with pytest.raises(ValueError, match="shard_index"):
        dino.main(["--dataset_config", "unused.toml", "--num_shards", str(num_shards), "--shard_index", str(shard_index)])
