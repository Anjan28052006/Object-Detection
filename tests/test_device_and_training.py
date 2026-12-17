"""Unit tests for hardware-portable device selection and dataset/training helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import src.device_utils as device_utils
from training.prepare_datasets import CUSTOM_TRAIN_CLASSES, _clamp_yolo_box


def test_device_detection_prefers_cuda_rocm_mps_cpu(monkeypatch) -> None:
    # 1. Simulated NVIDIA RTX 3050 4 GB CUDA
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda idx: "NVIDIA GeForce RTX 3050 Laptop GPU",
        get_device_properties=lambda idx: SimpleNamespace(total_memory=4 * (1024 ** 3)),
    )
    fake_torch = SimpleNamespace(
        cuda=fake_cuda,
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(device_utils, "torch", fake_torch)
    info = device_utils.detect_compute_device("auto")
    assert (info.device, info.backend, info.vram_gb, info.is_gpu) == ("cuda:0", "cuda", 4.0, True)
    prof = device_utils.recommend_training_profile(info)
    assert (prof.batch, prof.imgsz, prof.amp) == (8, 640, True)

    # 2. Simulated 12 GB NVIDIA GPU scales batch size automatically
    fake_cuda_12g = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda idx: "NVIDIA RTX 3060 12GB",
        get_device_properties=lambda idx: SimpleNamespace(total_memory=12 * (1024 ** 3)),
    )
    fake_torch_12g = SimpleNamespace(cuda=fake_cuda_12g, version=SimpleNamespace(hip=None), backends=fake_torch.backends)
    monkeypatch.setattr(device_utils, "torch", fake_torch_12g)
    prof12 = device_utils.recommend_training_profile(device_utils.detect_compute_device("auto"))
    assert prof12.batch == 32 and prof12.amp is True

    # 3. Simulated Linux AMD ROCm GPU
    fake_torch_rocm = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda idx: "AMD Radeon RX 7700 XT",
            get_device_properties=lambda idx: SimpleNamespace(total_memory=8 * (1024 ** 3)),
        ),
        version=SimpleNamespace(hip="6.2.0"),
        backends=fake_torch.backends,
    )
    monkeypatch.setattr(device_utils, "torch", fake_torch_rocm)
    rocm_info = device_utils.detect_compute_device("auto")
    assert rocm_info.backend == "rocm" and rocm_info.is_gpu is True
    assert device_utils.recommend_training_profile(rocm_info).batch == 16

    # 4. Simulated Apple Silicon MPS
    fake_torch_mps = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setattr(device_utils, "torch", fake_torch_mps)
    mps_info = device_utils.detect_compute_device("auto")
    assert (mps_info.device, mps_info.backend, mps_info.is_gpu) == ("mps", "mps", True)
    assert device_utils.recommend_training_profile(mps_info).batch == 12

    # 5. CPU-only fallback + graceful fallback when GPU is requested explicitly on CPU machine
    fake_torch_cpu = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(device_utils, "torch", fake_torch_cpu)
    cpu_info = device_utils.detect_compute_device("auto")
    assert (cpu_info.device, cpu_info.is_gpu) == ("cpu", False)
    cpu_prof = device_utils.recommend_training_profile(cpu_info)
    assert (cpu_prof.batch, cpu_prof.imgsz, cpu_prof.amp) == (4, 416, False)
    warn_info = device_utils.detect_compute_device("cuda:0")
    assert warn_info.device == "cpu" and "unavailable" in warn_info.warning.lower()


def test_training_profile_honors_user_overrides(monkeypatch) -> None:
    fake_torch_cpu = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(device_utils, "torch", fake_torch_cpu)
    info = device_utils.detect_compute_device("cpu")
    prof = device_utils.recommend_training_profile(
        info,
        batch_override=10,
        imgsz_override=512,
        workers_override=2,
        amp_override=True,
    )
    assert (prof.batch, prof.imgsz, prof.workers, prof.amp) == (10, 512, 2, True)


def test_dataset_classes_and_box_clamping() -> None:
    for req in ("pen", "pencil", "keys", "wallet", "glasses", "headphones"):
        assert req in CUSTOM_TRAIN_CLASSES
    assert _clamp_yolo_box(0.5, 0.5, 0.4, 0.2) == pytest.approx((0.5, 0.5, 0.4, 0.2))
    clamped = _clamp_yolo_box(-0.05, 0.5, 0.2, 0.2)
    assert clamped is not None and 0.0 <= clamped[0] <= 1.0
    assert _clamp_yolo_box(0.5, 0.5, 0.0005, 0.5) is None
