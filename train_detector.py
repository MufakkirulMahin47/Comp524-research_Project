"""Fine-tune a small DFDC frame classifier and export it for app.py.

This script needs the DFDC videos and their metadata.json files locally. It
does not download the dataset or make a model from unlabeled media.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_SIZE = 224
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]


def resolve_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_DIR / path


def discover_records(data_root: Path) -> list[dict[str, Any]]:
    """Read DFDC metadata.json files; video files should be beside each JSON."""
    records_by_path: dict[str, dict[str, Any]] = {}
    metadata_files = sorted(data_root.rglob("metadata.json"))
    if not metadata_files:
        raise RuntimeError(f"No metadata.json files found under {data_root}")

    for metadata_path in metadata_files:
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Skipping unreadable metadata file {metadata_path}: {exc}")
            continue
        if not isinstance(metadata, dict):
            continue

        for filename, details in metadata.items():
            if not isinstance(details, dict):
                continue
            label = str(details.get("label", "")).strip().upper()
            if label not in {"REAL", "FAKE"}:
                continue

            relative_path = Path(str(filename))
            video_path = relative_path if relative_path.is_absolute() else metadata_path.parent / relative_path
            if not video_path.is_file():
                print(f"Video listed in metadata was not found; skipping: {video_path}")
                continue

            original = details.get("original")
            group_name = Path(str(original)).stem.lower() if original else relative_path.stem.lower()
            resolved = str(video_path.resolve())
            records_by_path[resolved] = {
                "path": Path(resolved),
                "label": 1 if label == "FAKE" else 0,
                "group": group_name,
            }

    records = list(records_by_path.values())
    if not records:
        raise RuntimeError("No labeled, readable video records were found beside the metadata files.")
    return records


def balanced_sample(records: list[dict[str, Any]], maximum_per_class: int, seed: int):
    rng = random.Random(seed)
    by_label = {0: [], 1: []}
    for record in records:
        by_label[record["label"]].append(record)
    rng.shuffle(by_label[0])
    rng.shuffle(by_label[1])
    selected = []
    for label in (0, 1):
        subset = by_label[label][:maximum_per_class] if maximum_per_class > 0 else by_label[label]
        if not subset:
            raise RuntimeError("The dataset needs both REAL and FAKE labeled videos.")
        selected.extend(subset)
    return selected


def split_by_original(records: list[dict[str, Any]], validation_fraction: float, seed: int):
    """Keep a source video and its known manipulations in the same split."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["group"]].append(record)
    group_names = list(groups)
    if len(group_names) < 2:
        raise RuntimeError("At least two source-video groups are needed for a train/validation split.")

    validation_count = max(1, int(round(len(group_names) * validation_fraction)))
    validation_count = min(validation_count, len(group_names) - 1)
    rng = random.Random(seed)

    for _ in range(500):
        shuffled = group_names[:]
        rng.shuffle(shuffled)
        validation_groups = set(shuffled[:validation_count])
        training = [record for record in records if record["group"] not in validation_groups]
        validation = [record for record in records if record["group"] in validation_groups]
        if all(any(r["label"] == label for r in subset) for subset in (training, validation) for label in (0, 1)):
            return training, validation

    raise RuntimeError(
        "Could not make a group-separated split containing REAL and FAKE videos in both sets. "
        "Use more videos or a larger DFDC subset."
    )


def frame_as_training_image(frame_bgr: np.ndarray, face_cascade) -> Image.Image:
    """Use the same largest-face Haar crop as the app, falling back to the full frame."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )
    if len(faces):
        x, y, width, height = max(faces, key=lambda box: int(box[2]) * int(box[3]))
        rgb = rgb[int(y):int(y + height), int(x):int(x + width)]
    return Image.fromarray(rgb)


def frame_cache_id(training_records, validation_records, frames_per_video: int, seed: int) -> str:
    digest = hashlib.sha256()
    digest.update(f"{frames_per_video}:{seed}".encode("utf-8"))
    for split_name, split_records in (("train", training_records), ("validation", validation_records)):
        digest.update(split_name.encode("utf-8"))
        for record in sorted(split_records, key=lambda item: str(item["path"])):
            stat = record["path"].stat()
            digest.update(
                f"{record['path']}:{record['label']}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
            )
    return digest.hexdigest()[:12]


def extract_frames(records, split_name: str, cache_root: Path, frames_per_video: int, face_cascade):
    extracted = 0
    skipped = 0
    for index, record in enumerate(records, start=1):
        capture = cv2.VideoCapture(str(record["path"]))
        if not capture.isOpened():
            skipped += 1
            capture.release()
            continue

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count < 1:
            skipped += 1
            capture.release()
            continue

        sample_count = min(frames_per_video, frame_count)
        positions = np.linspace(0, frame_count - 1, num=sample_count, dtype=int)
        output_class = "1_fake" if record["label"] == 1 else "0_real"
        output_dir = cache_root / split_name / output_class
        output_dir.mkdir(parents=True, exist_ok=True)
        token = hashlib.sha1(str(record["path"]).encode("utf-8")).hexdigest()[:14]

        video_frames = 0
        for frame_number, position in enumerate(positions):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            image = frame_as_training_image(frame, face_cascade)
            output_path = output_dir / f"{token}_{frame_number}.jpg"
            image.save(output_path, format="JPEG", quality=92)
            video_frames += 1
        capture.release()
        if video_frames:
            extracted += video_frames
        else:
            skipped += 1
        if index % 100 == 0 or index == len(records):
            print(f"{split_name}: processed {index}/{len(records)} videos")

    return extracted, skipped


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    total = 0
    true_positive = false_positive = false_negative = true_negative = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            total_loss += float(criterion(logits, labels).item()) * labels.size(0)
            predictions = logits.argmax(dim=1)
            total += labels.size(0)
            true_positive += int(((predictions == 1) & (labels == 1)).sum().item())
            false_positive += int(((predictions == 1) & (labels == 0)).sum().item())
            false_negative += int(((predictions == 0) & (labels == 1)).sum().item())
            true_negative += int(((predictions == 0) & (labels == 0)).sum().item())

    accuracy = (true_positive + true_negative) / total if total else 0.0
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "loss": total_loss / total if total else 0.0,
        "accuracy": accuracy,
        "precision_fake": precision,
        "recall_fake": recall,
        "true_positive_fake": true_positive,
        "false_positive_fake": false_positive,
        "false_negative_fake": false_negative,
        "true_negative_real": true_negative,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a DFDC frame detector and export models/detector.onnx."
    )
    parser.add_argument("--data", required=True, help="Extracted DFDC folder containing metadata.json files and videos")
    parser.add_argument("--max-videos-per-class", type=int, default=500)
    parser.add_argument("--frames-per-video", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--from-scratch", action="store_true", help="Do not download ImageNet initialization weights")
    parser.add_argument("--output", default="models/detector.onnx")
    parser.add_argument("--config-output", default="models/detector_config.json")
    parser.add_argument("--checkpoint-output", default="models/detector_checkpoint.pth")
    parser.add_argument("--cache-dir", default=".dfdc_training_cache")
    args = parser.parse_args()

    if args.max_videos_per_class < 2 or args.frames_per_video < 1 or args.epochs < 1:
        parser.error("Use at least 2 videos per class, 1 frame per video, and 1 epoch.")
    if not 0.05 <= args.validation_fraction <= 0.5:
        parser.error("--validation-fraction must be between 0.05 and 0.5.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_root = Path(args.data).expanduser().resolve()
    if not data_root.is_dir():
        parser.error(f"DFDC directory does not exist: {data_root}")

    records = discover_records(data_root)
    selected = balanced_sample(records, args.max_videos_per_class, args.seed)
    training_records, validation_records = split_by_original(
        selected, args.validation_fraction, args.seed
    )
    print(
        f"Selected {len(selected)} videos: "
        f"{sum(r['label'] == 0 for r in selected)} REAL, "
        f"{sum(r['label'] == 1 for r in selected)} FAKE."
    )
    print(f"Split into {len(training_records)} training and {len(validation_records)} validation videos by original source.")

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    if face_cascade.empty():
        raise RuntimeError("OpenCV's Haar face detector could not be loaded.")

    cache_signature = frame_cache_id(
        training_records, validation_records, args.frames_per_video, args.seed
    )
    cache_root = resolve_project_path(args.cache_dir) / cache_signature
    train_images, train_skipped = extract_frames(
        training_records, "train", cache_root, args.frames_per_video, face_cascade
    )
    validation_images, validation_skipped = extract_frames(
        validation_records, "validation", cache_root, args.frames_per_video, face_cascade
    )
    print(f"Extracted {train_images} training and {validation_images} validation frames.")
    if train_skipped or validation_skipped:
        print(f"Skipped videos that could not be decoded: train={train_skipped}, validation={validation_skipped}.")
    if train_images == 0 or validation_images == 0:
        raise RuntimeError("No usable frames were extracted. Check video codecs and the DFDC folder layout.")

    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )
    validation_transform = transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )
    train_dataset = datasets.ImageFolder(cache_root / "train", transform=train_transform)
    validation_dataset = datasets.ImageFolder(cache_root / "validation", transform=validation_transform)
    expected_classes = ["0_real", "1_fake"]
    if train_dataset.classes != expected_classes or validation_dataset.classes != expected_classes:
        raise RuntimeError(
            "Training data must contain both REAL and FAKE frames. "
            f"Found train={train_dataset.classes}, validation={validation_dataset.classes}."
        )

    device = choose_device()
    print(f"Training on {device}; classes are {train_dataset.class_to_idx}.")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    weights = None if args.from_scratch else models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    classifier_inputs = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(classifier_inputs, 2)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_accuracy = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_metrics = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * labels.size(0)
            seen += labels.size(0)

        metrics = evaluate(model, validation_loader, device, criterion)
        train_loss = running_loss / seen if seen else 0.0
        print(
            f"Epoch {epoch}/{args.epochs}: train_loss={train_loss:.4f}, "
            f"validation_accuracy={metrics['accuracy']:.3f}, "
            f"fake_precision={metrics['precision_fake']:.3f}, "
            f"fake_recall={metrics['recall_fake']:.3f}"
        )
        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = metrics

    model.load_state_dict(best_state)
    model = model.to("cpu").eval()
    onnx_path = resolve_project_path(args.output)
    config_path = resolve_project_path(args.config_output)
    checkpoint_path = resolve_project_path(args.checkpoint_output)
    for output_path in (onnx_path, config_path, checkpoint_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "architecture": "mobilenet_v3_small",
        "class_order": ["REAL", "FAKE"],
        "model_state_dict": best_state,
        "validation_metrics": best_metrics,
        "input_size": INPUT_SIZE,
        "mean": IMAGE_MEAN,
        "std": IMAGE_STD,
        "crop_largest_face": True,
    }
    torch.save(checkpoint, checkpoint_path)

    example_input = torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.float32)
    torch.onnx.export(
        model,
        (example_input,),
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamo=True,
    )

    config = {
        "input_size": INPUT_SIZE,
        "mean": IMAGE_MEAN,
        "std": IMAGE_STD,
        "output_type": "logits",
        "fake_index": 1,
        "crop_largest_face": True,
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    print("\nTraining complete.")
    print(f"ONNX model: {onnx_path}")
    print(f"App config: {config_path}")
    print(f"PyTorch checkpoint: {checkpoint_path}")
    print(f"Best validation metrics: {json.dumps(best_metrics, indent=2)}")
    print("Restart Streamlit to load the model. These validation scores are not a substitute for a separate final test set.")


if __name__ == "__main__":
    main()
