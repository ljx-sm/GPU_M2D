"""Frozen identities for the GPU-only model-scale extension (2026-11-12)."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "artifacts/g11_scale"
MODELS_ROOT = ROOT / "models"
PREP = PROJECT / "tools/g7_prep"
PYTHON = Path("/data1/luojx/miniforge3/envs/vit_fault/bin/python")
MODELOPT_PYTHON = Path("/data1/luojx/REMU/.local/deps/modelopt-venv/bin/python")
MODELS = {
    "resnet101": ("ResNet-101", "resnet101.a1_in1k"),
    "resnet152": ("ResNet-152", "resnet152.a1_in1k"),
    "deit_tiny_patch16_224": ("DeiT-T", "deit_tiny_patch16_224.fb_in1k"),
    "deit_base_patch16_224": ("DeiT-B", "deit_base_patch16_224.fb_in1k"),
}
UPLOADS = {
    "resnet101": "resnet101_a1_0-cdcb52a9.pth",
    "resnet152": "resnet152_a1_0-2eee8a7a.pth",
    "deit_tiny_patch16_224": "deit_tiny_patch16_224-a1311bcf.pth",
    "deit_base_patch16_224": "deit_base_patch16_224-b5f2ef4d.pth",
}
BERS = (1e-7, 5e-7, 1e-6, 3e-6, 5e-6, 7e-6, 1e-5)
EVAL_CSV = Path("/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv")
CALIB_CSV = Path("/data1/luojx/datasets/imagenet1k/splits/g7_calib_1000_perclass1.csv")


def workload(model):
    if model not in MODELS:
        raise ValueError(model)
    return "g11_imagenet1k_" + model


def environment(device=0):
    import os
    env = os.environ.copy()
    libs = ["/data1/luojx/REMU/.local/deps/tensorrt-8.6.1/tensorrt_libs",
            "/data1/luojx/REMU/.local/deps/cudnn-8.9.7.29/nvidia/cudnn/lib",
            "/usr/local/cuda-12.4/lib64"]
    env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")])
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["HF_HOME"] = str(ROOT / "download_cache/huggingface")
    env["TORCH_HOME"] = str(ROOT / "download_cache/torch")
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return env
