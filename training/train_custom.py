"""Hardware-portable YOLO fine-tuning entry point.

Automatically discovers available accelerators (NVIDIA CUDA, AMD ROCm, Apple
Silicon MPS, Intel XPU, or CPU fallback) and selects conservative VRAM-aware
hyperparameters (`batch`, `imgsz`, `workers`, `amp`), while keeping every
setting configurable through CLI arguments.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from typing import Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import BASE_DIR, MODELS_DIR  # noqa: E402
from src.device_utils import clear_device_cache, detect_compute_device, recommend_training_profile  # noqa: E402

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover
    YOLO = None  # type: ignore[assignment]
    _ULTRA_ERR: Optional[Exception] = exc
else:
    _ULTRA_ERR = None


def run_training(
    data_yaml: Path,
    base_model: str = "yolov8s.pt",
    epochs: int = 35,
    device: str = "auto",
    batch: Optional[int] = None,
    imgsz: Optional[int] = None,
    workers: Optional[int] = None,
    amp: Optional[bool] = None,
    patience: int = 12,
    project_dir: Path = BASE_DIR / "runs" / "detect",
    run_name: str = "everyday_custom",
    export_path: Path = MODELS_DIR / "everyday_custom_best.pt",
) -> Path:
    """Fine-tune YOLO on `data_yaml` using auto-scaled portable device settings."""
    if YOLO is None:
        raise RuntimeError(f"Ultralytics is required for training: {_ULTRA_ERR}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    dev_info = detect_compute_device(device)
    if dev_info.warning:
        print(f"[WARNING] {dev_info.warning}")
    profile = recommend_training_profile(
        dev_info,
        batch_override=batch,
        imgsz_override=imgsz,
        workers_override=workers,
        amp_override=amp,
    )
    vram_note = f", {dev_info.vram_gb:.2f} GB VRAM" if dev_info.vram_gb is not None else ""
    print(f"[TRAIN] Device: {dev_info.device} ({dev_info.backend}: {dev_info.name}{vram_note})")
    print(
        f"[TRAIN] Profile: base={base_model}, epochs={epochs}, batch={profile.batch}, "
        f"imgsz={profile.imgsz}, workers={profile.workers}, amp={profile.amp}"
    )

    model = YOLO(base_model)
    try:
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=profile.imgsz,
            batch=profile.batch,
            workers=profile.workers,
            device=profile.device,
            amp=profile.amp,
            cache=profile.cache,
            patience=patience,
            project=str(project_dir),
            name=run_name,
            exist_ok=True,
            # Geometric & color robustness for horizontal pens and varying room lighting
            degrees=18.0,
            fliplr=0.5,
            scale=0.5,
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.4,
            mosaic=0.8,
            close_mosaic=min(8, max(2, epochs // 5)),
            verbose=True,
        )
    finally:
        clear_device_cache(dev_info)

    save_dir = Path(getattr(results, "save_dir", project_dir / run_name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        last_pt = save_dir / "weights" / "last.pt"
        if last_pt.is_file():
            best_pt = last_pt
        else:
            raise RuntimeError(f"Training completed without saving weights inside {save_dir}")

    export_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, export_path)
    print(f"[TRAIN] Exported best model -> {export_path}")

    # Run validation metrics check cleanly on the exported checkpoint.
    val_model = YOLO(str(export_path))
    val_res = val_model.val(
        data=str(data_yaml),
        imgsz=profile.imgsz,
        batch=profile.batch,
        workers=profile.workers,
        device=profile.device,
        verbose=True,
    )
    clear_device_cache(dev_info)
    box_metrics = getattr(val_res, "box", None)
    if box_metrics is not None:
        print(
            f"[VAL] mAP50={getattr(box_metrics, 'map50', 0.0):.4f}, "
            f"mAP50-95={getattr(box_metrics, 'map', 0.0):.4f}"
        )
    return export_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hardware-portable YOLO custom training script.")
    parser.add_argument("--data", type=Path, default=BASE_DIR / "datasets" / "everyday_objects" / "data.yaml")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Pretrained base YOLO checkpoint.")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda:0 | mps | xpu")
    parser.add_argument("--batch", type=int, default=None, help="Override auto batch size.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override auto image size.")
    parser.add_argument("--workers", type=int, default=None, help="Override DataLoader worker count.")
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--export", type=Path, default=MODELS_DIR / "everyday_custom_best.pt")

    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true", help="Force mixed precision (AMP).")
    amp_group.add_argument("--no-amp", dest="amp", action="store_false", help="Disable mixed precision (AMP).")
    parser.set_defaults(amp=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_training(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        device=args.device,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        amp=args.amp,
        patience=args.patience,
        export_path=args.export,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
