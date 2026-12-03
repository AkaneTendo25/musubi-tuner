from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.validation import validate_inference_config


def test_typed_h3_inference_reference_route_matches_cache(tmp_path):
    cfg = ProjectConfig(project_dir=str(tmp_path))
    cfg.caching.h3_task = "ref2va"
    cfg.caching.h3_reference_route = "text_only"
    cfg.inference.model_type = "minimax_h3"
    cfg.inference.h3_model = "model.safetensors"
    cfg.inference.h3_frame_count = 22
    cfg.inference.lora_weight = "adapter.safetensors"
    cfg.inference.prompt = "scene"
    cfg.inference.h3_reference_route = "text_only"
    assert not any("reference route" in issue["message"] for issue in validate_inference_config(cfg)["warnings"])
    cfg.inference.extra_args = "--h3_reference_r qwen_image_only"
    assert any("reference route" in issue["message"] for issue in validate_inference_config(cfg)["warnings"])
