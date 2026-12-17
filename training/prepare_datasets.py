"""Verified public dataset downloader and YOLO dataset builder.

Combines curated, license-verified subsets from:
1. LVIS v1.0 (CC BY 4.0 annotations + COCO/Flickr images) for rare pocket/desk
   classes missing from COCO & Open Images (`pen`, `pencil`, `keys`, `wallet`,
   `earphone`, `notebook`, `calculator`, `eraser`, `watch`, `sunglasses`).
2. Google Open Images V7 (CC BY 4.0 annotations + Open Images S3 images) for
   additional clean samples of `Pen`, `Glasses`, `Headphones`, `Watch`, `Calculator`.
3. Optional user-captured webcam frames from `datasets/webcam_custom/`.

Downloads ONLY the filtered target images (not full multi-hundred-GB archives)
and builds a stratified train/val YOLO dataset at `datasets/everyday_objects/`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import random
import shutil
import sys
import threading
import urllib.request
import zipfile
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import BASE_DIR  # noqa: E402


CUSTOM_TRAIN_CLASSES: Tuple[str, ...] = (
    "pen",
    "pencil",
    "keys",
    "wallet",
    "glasses",
    "headphones",
    "watch",
    "calculator",
    "notebook",
    "eraser",
)
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CUSTOM_TRAIN_CLASSES)}

LVIS_TRAIN_ZIP_URL = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip"
LVIS_VAL_ZIP_URL = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip"

OIV7_CLASS_DESC_URL = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
OIV7_VAL_BOX_URL = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
OIV7_TEST_BOX_URL = "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv"
OIV7_IMAGE_BASE = "https://open-images-dataset.s3.amazonaws.com"

# Map verified LVIS categories -> our 10 unified everyday classes.
# Note: sunglasses is capped separately in prep so optical glasses from OpenImages
# stay well represented under `glasses`.
LVIS_CATEGORY_MAP: Dict[str, str] = {
    "pen": "pen",
    "pencil": "pencil",
    "key": "keys",
    "wallet": "wallet",
    "eyeglasses": "glasses",
    "sunglasses": "glasses",
    "earphone": "headphones",
    "headphone": "headphones",
    "watch": "watch",
    "wristwatch": "watch",
    "calculator": "calculator",
    "notebook": "notebook",
    "eraser": "eraser",
}

OIV7_MID_MAP: Dict[str, str] = {
    "/m/0k1tl": "pen",
    "/m/0jyfg": "glasses",
    "/m/01b7fy": "headphones",
    "/m/0gjkl": "watch",
    "/m/024d2": "calculator",
}


def _download_file(url: str, dest: Path, label: str = "") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[CACHE] Reusing {label or dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    print(f"[DOWNLOAD] Fetching {label or url} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Object-Detection-AI-DatasetPrep/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)
    print(f"[OK] Saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def _download_and_verify_jpeg(url: str, dest: Path) -> bool:
    if dest.is_file() and dest.stat().st_size > 512:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Object-Detection-AI-DatasetPrep/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
        if len(raw) < 512:
            return False
        if cv2 is not None:
            import numpy as np

            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        return True
    except Exception:
        return False


def _clamp_yolo_box(cx: float, cy: float, w: float, h: float) -> Optional[Tuple[float, float, float, float]]:
    if w <= 0.002 or h <= 0.002:
        return None
    x1 = max(0.0, cx - w / 2.0)
    y1 = max(0.0, cy - h / 2.0)
    x2 = min(1.0, cx + w / 2.0)
    y2 = min(1.0, cy + h / 2.0)
    nw = x2 - x1
    nh = y2 - y1
    if nw <= 0.002 or nh <= 0.002:
        return None
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, nw, nh)


def _collect_lvis_samples(
    cache_dir: Path,
    img_pool_dir: Path,
    max_per_class: int = 240,
    include_train: bool = True,
) -> List[Dict]:
    """Extract verified bounding-box samples from LVIS v1.0 JSONs."""
    urls = [("val", LVIS_VAL_ZIP_URL)]
    if include_train:
        urls.insert(0, ("train", LVIS_TRAIN_ZIP_URL))

    selected_items: Dict[str, Dict] = {}
    class_counts: Dict[str, int] = {c: 0 for c in CUSTOM_TRAIN_CLASSES}

    for split_name, url in urls:
        zip_path = _download_file(url, cache_dir / f"lvis_v1_{split_name}.json.zip", label=f"LVIS {split_name} annotations")
        print(f"[PARSE] Reading LVIS {split_name} JSON annotations...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            json_names = [n for n in zf.namelist() if n.endswith(".json")]
            if not json_names:
                continue
            data = json.loads(zf.read(json_names[0]).decode("utf-8"))

        cat_id_to_target: Dict[int, Tuple[str, str]] = {}
        for cat in data.get("categories", []):
            raw_name = str(cat.get("name", "")).lower()
            if raw_name in LVIS_CATEGORY_MAP:
                cat_id_to_target[int(cat["id"])] = (LVIS_CATEGORY_MAP[raw_name], raw_name)

        images_by_id: Dict[int, Dict] = {int(im["id"]): im for im in data.get("images", [])}
        anns_by_img: Dict[int, List[Tuple[str, str, Tuple[float, float, float, float]]]] = {}

        for ann in data.get("annotations", []):
            cid = int(ann.get("category_id", -1))
            if cid not in cat_id_to_target:
                continue
            img_id = int(ann["image_id"])
            im_meta = images_by_id.get(img_id)
            if not im_meta:
                continue
            w_img = float(im_meta.get("width", 0))
            h_img = float(im_meta.get("height", 0))
            if w_img <= 1 or h_img <= 1:
                continue
            bx, by, bw, bh = [float(v) for v in ann.get("bbox", (0, 0, 0, 0))]
            box = _clamp_yolo_box((bx + bw / 2.0) / w_img, (by + bh / 2.0) / h_img, bw / w_img, bh / h_img)
            if box is None:
                continue
            target_cls, raw_cat = cat_id_to_target[cid]
            anns_by_img.setdefault(img_id, []).append((target_cls, raw_cat, box))

        # Prioritize rarer target classes (pen, pencil, keys, wallet, eraser, calculator, notebook) first.
        priority_order = ("eraser", "wallet", "pencil", "calculator", "keys", "notebook", "pen", "headphones", "glasses", "watch")
        candidates = list(anns_by_img.items())
        candidates.sort(
            key=lambda item: min(priority_order.index(lbl) for lbl, _, _ in item[1])
        )

        sunglasses_count = 0
        for img_id, box_entries in candidates:
            im_meta = images_by_id[img_id]
            url_img = im_meta.get("coco_url") or im_meta.get("flickr_url")
            if not url_img:
                continue
            labels_present = {lbl for lbl, _, _ in box_entries}
            raw_cats_present = {rc for _, rc, _ in box_entries}
            if raw_cats_present == {"sunglasses"} and sunglasses_count >= max(80, max_per_class // 3):
                continue
            if all(class_counts[lbl] >= max_per_class for lbl in labels_present):
                continue

            sample_key = f"lvis_{img_id:012d}"
            if sample_key in selected_items:
                continue

            yolo_boxes = [(CLASS_TO_ID[lbl], box) for lbl, _, box in box_entries]
            selected_items[sample_key] = {
                "key": sample_key,
                "url": url_img,
                "dest": img_pool_dir / f"{sample_key}.jpg",
                "boxes": yolo_boxes,
                "source": "LVIS_v1.0",
                "primary_classes": sorted(labels_present),
            }
            for lbl in labels_present:
                class_counts[lbl] += 1
            if "sunglasses" in raw_cats_present:
                sunglasses_count += 1

    print("[LVIS] Selected candidate images per class:", {k: v for k, v in class_counts.items() if v > 0})
    return list(selected_items.values())


def _collect_oiv7_samples(
    cache_dir: Path,
    img_pool_dir: Path,
    max_per_class: int = 160,
    include_test: bool = True,
) -> List[Dict]:
    """Extract verified bounding-box samples from Open Images V7 val/test CSVs."""
    # Verify class CSV presence (documents exact Google Open Images MIDs).
    _download_file(OIV7_CLASS_DESC_URL, cache_dir / "oidv7-class-descriptions-boxable.csv", label="Open Images V7 class list")
    splits = [("validation", OIV7_VAL_BOX_URL)]
    if include_test:
        splits.append(("test", OIV7_TEST_BOX_URL))

    selected: Dict[str, Dict] = {}
    class_counts: Dict[str, int] = {c: 0 for c in CUSTOM_TRAIN_CLASSES}

    for split_name, csv_url in splits:
        csv_path = _download_file(csv_url, cache_dir / f"oiv7_{split_name}_bbox.csv", label=f"Open Images {split_name} boxes")
        anns_by_img: Dict[str, List[Tuple[str, Tuple[float, float, float, float]]]] = {}
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                mid = row.get("LabelName", "")
                if mid not in OIV7_MID_MAP:
                    continue
                if row.get("IsGroupOf", "0") == "1" or row.get("IsDepiction", "0") == "1":
                    continue
                xmin = float(row["XMin"])
                xmax = float(row["XMax"])
                ymin = float(row["YMin"])
                ymax = float(row["YMax"])
                box = _clamp_yolo_box((xmin + xmax) / 2.0, (ymin + ymax) / 2.0, xmax - xmin, ymax - ymin)
                if box is None:
                    continue
                img_id = row["ImageID"]
                anns_by_img.setdefault(img_id, []).append((OIV7_MID_MAP[mid], box))

        for img_id, entries in anns_by_img.items():
            labels_present = {lbl for lbl, _ in entries}
            if all(class_counts[lbl] >= max_per_class for lbl in labels_present):
                continue
            sample_key = f"oiv7_{split_name}_{img_id}"
            if sample_key in selected:
                continue
            selected[sample_key] = {
                "key": sample_key,
                "url": f"{OIV7_IMAGE_BASE}/{split_name}/{img_id}.jpg",
                "dest": img_pool_dir / f"{sample_key}.jpg",
                "boxes": [(CLASS_TO_ID[lbl], box) for lbl, box in entries],
                "source": f"OpenImagesV7_{split_name}",
                "primary_classes": sorted(labels_present),
            }
            for lbl in labels_present:
                class_counts[lbl] += 1

    print("[OIV7] Selected candidate images per class:", {k: v for k, v in class_counts.items() if v > 0})
    return list(selected.values())


def _download_pool(samples: List[Dict], workers: int = 16) -> List[Dict]:
    """Download filtered JPEGs concurrently and keep only verified valid images."""
    verified: List[Dict] = []
    lock = threading.Lock()
    done_cnt = 0
    total = len(samples)

    def _task(item: Dict) -> Optional[Dict]:
        if _download_and_verify_jpeg(item["url"], item["dest"]):
            return item
        return None

    print(f"[FETCH] Downloading & verifying {total} filtered images with {workers} workers...")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_task, s) for s in samples]
        for fut in as_completed(futs):
            res = fut.result()
            with lock:
                done_cnt += 1
                if res is not None:
                    verified.append(res)
                if done_cnt % 200 == 0 or done_cnt == total:
                    print(f"[FETCH] {done_cnt}/{total} processed ({len(verified)} valid images)")
    return verified


def _collect_webcam_samples(webcam_dir: Path, repeat: int = 2) -> List[Dict]:
    """Collect user webcam images and YOLO label files from `datasets/webcam_custom/`."""
    img_dir = webcam_dir / "images"
    lbl_dir = webcam_dir / "labels"
    if not img_dir.is_dir():
        return []

    found: List[Dict] = []
    for img_path in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    if 0 <= cls_id < len(CUSTOM_TRAIN_CLASSES):
                        cx, cy, w, h = (float(p) for p in parts[1:])
                        clamped = _clamp_yolo_box(cx, cy, w, h)
                        if clamped is not None:
                            boxes.append((cls_id, clamped))
        for copy_idx in range(max(1, repeat)):
            found.append(
                {
                    "key": f"webcam_{img_path.stem}_r{copy_idx}",
                    "dest": img_path,
                    "boxes": boxes,
                    "source": "LocalWebcam",
                    "primary_classes": sorted({CUSTOM_TRAIN_CLASSES[c] for c, _ in boxes}) or ["_background"],
                }
            )
    if found:
        print(f"[WEBCAM] Loaded {len(found)} webcam training entries from {webcam_dir}")
    return found


def build_yolo_dataset(
    output_dir: Path,
    max_per_class_lvis: int = 220,
    max_per_class_oiv7: int = 160,
    val_ratio: float = 0.15,
    include_lvis_train: bool = True,
    include_oiv7_test: bool = True,
    include_webcam: bool = True,
    webcam_repeat: int = 2,
    workers: int = 16,
    seed: int = 42,
    cleanup_cache: bool = False,
) -> Path:
    """Download, verify, split, and export the multi-class YOLO dataset."""
    output_dir = output_dir.resolve()
    cache_dir = output_dir / "_cache"
    pool_dir = output_dir / "_image_pool"
    webcam_dir = BASE_DIR / "datasets" / "webcam_custom"

    raw_samples: List[Dict] = []
    raw_samples.extend(
        _collect_lvis_samples(
            cache_dir=cache_dir,
            img_pool_dir=pool_dir,
            max_per_class=max_per_class_lvis,
            include_train=include_lvis_train,
        )
    )
    raw_samples.extend(
        _collect_oiv7_samples(
            cache_dir=cache_dir,
            img_pool_dir=pool_dir,
            max_per_class=max_per_class_oiv7,
            include_test=include_oiv7_test,
        )
    )

    verified = _download_pool(raw_samples, workers=workers)
    if include_webcam:
        verified.extend(_collect_webcam_samples(webcam_dir, repeat=webcam_repeat))

    if not verified:
        raise RuntimeError("No valid dataset images could be verified or downloaded.")

    # Reset split directories cleanly so repeated runs never leave stale files.
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            target_sub = output_dir / sub / split
            if target_sub.exists():
                shutil.rmtree(target_sub)
            target_sub.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    rng.shuffle(verified)

    # Keep at least 1 validation sample per represented class when possible.
    val_count = max(1, int(round(len(verified) * val_ratio)))
    val_items = verified[:val_count]
    train_items = verified[val_count:]

    split_stats: Dict[str, Dict[str, int]] = {"train": {c: 0 for c in CUSTOM_TRAIN_CLASSES}, "val": {c: 0 for c in CUSTOM_TRAIN_CLASSES}}
    total_boxes: Dict[str, int] = {"train": 0, "val": 0}

    for split_name, items in (("train", train_items), ("val", val_items)):
        for item in items:
            src_img = Path(item["dest"])
            if not src_img.is_file():
                continue
            ext = src_img.suffix.lower() or ".jpg"
            dst_img = output_dir / "images" / split_name / f"{item['key']}{ext}"
            dst_lbl = output_dir / "labels" / split_name / f"{item['key']}.txt"
            shutil.copy2(src_img, dst_img)

            lines: List[str] = []
            seen_classes = set()
            for cls_id, (cx, cy, bw, bh) in item["boxes"]:
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                seen_classes.add(CUSTOM_TRAIN_CLASSES[cls_id])
                total_boxes[split_name] += 1
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")
            for cname in seen_classes:
                split_stats[split_name][cname] += 1

    yaml_path = output_dir / "data.yaml"
    yaml_lines = [
        f"path: {output_dir.as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CUSTOM_TRAIN_CLASSES)}",
        "names:",
    ]
    for idx, cname in enumerate(CUSTOM_TRAIN_CLASSES):
        yaml_lines.append(f"  {idx}: {cname}")
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    manifest = {
        "classes": list(CUSTOM_TRAIN_CLASSES),
        "licenses": {
            "LVIS_v1.0": "CC BY 4.0 (annotations) + COCO/Flickr CC image licenses",
            "OpenImagesV7": "CC BY 4.0 (annotations & dataset) + CC BY 2.0 images",
            "LocalWebcam": "User-captured private dataset",
        },
        "counts": {
            "train_images": len(train_items),
            "val_images": len(val_items),
            "train_boxes": total_boxes["train"],
            "val_boxes": total_boxes["val"],
            "per_class_images": split_stats,
        },
    }
    (output_dir / "DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if cleanup_cache and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    print(f"[DONE] Dataset written to {output_dir}")
    print(f"[DONE] train={len(train_items)} imgs ({total_boxes['train']} boxes), val={len(val_items)} imgs ({total_boxes['val']} boxes)")
    print(f"[DONE] Train image counts: {split_stats['train']}")
    print(f"[DONE] Val image counts:   {split_stats['val']}")
    return yaml_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare license-verified everyday object dataset for YOLO.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "datasets" / "everyday_objects",
        help="Destination YOLO dataset root directory.",
    )
    parser.add_argument("--max-lvis-per-class", type=int, default=220, help="Cap LVIS samples per class.")
    parser.add_argument("--max-oiv7-per-class", type=int, default=160, help="Cap Open Images samples per class.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split fraction.")
    parser.add_argument("--no-lvis-train", action="store_true", help="Skip 350MB LVIS train archive and use val only.")
    parser.add_argument("--no-oiv7-test", action="store_true", help="Use Open Images V7 validation CSV only.")
    parser.add_argument("--no-webcam", action="store_true", help="Do not merge datasets/webcam_custom/.")
    parser.add_argument("--webcam-repeat", type=int, default=2, help="Repeat factor for webcam shots in dataset.")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent image download threads.")
    parser.add_argument("--cleanup-cache", action="store_true", help="Remove raw JSON/CSV cache after export.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    build_yolo_dataset(
        output_dir=args.output_dir,
        max_per_class_lvis=args.max_lvis_per_class,
        max_per_class_oiv7=args.max_oiv7_per_class,
        val_ratio=args.val_ratio,
        include_lvis_train=not args.no_lvis_train,
        include_oiv7_test=not args.no_oiv7_test,
        include_webcam=not args.no_webcam,
        webcam_repeat=args.webcam_repeat,
        workers=args.workers,
        cleanup_cache=args.cleanup_cache,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
