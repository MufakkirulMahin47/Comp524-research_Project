from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import ExifTags, Image


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = APP_DIR / "models" / "detector.onnx"
DEFAULT_CONFIG = APP_DIR / "models" / "detector_config.json"
PRETRAINED_MODEL_REPO = "Deckard618/imdet"
PRETRAINED_MODEL_REVISION = "5c957f2ccc4240b725ae4eb060c17214a017e2c1"
PRETRAINED_MODEL_FILE = "pe_tiny/model.onnx"
PRETRAINED_MODEL_SHA256 = "87cf796d2ca7cd20039e17c4be40ff4559f58d16d29410e38e3fb8234e60c10e"
PRETRAINED_CONFIG = {
    "model_id": PRETRAINED_MODEL_REPO,
    "input_size": 256,
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
    "output_type": "logits",
    "fake_index": 0,
    "crop_largest_face": False,
    "resize_mode": "shorter_side_center_crop",
}
MAX_FILE_BYTES = 200 * 1024 * 1024
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
SUPPORTED_EXTENSIONS = sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS)


st.set_page_config(
    page_title="Media Evidence Review",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f6f8fb; }
    [data-testid="stSidebar"] { background: #101827; }
    [data-testid="stSidebar"] * { color: #eef3fb; }
    .hero { padding: 1.6rem 1.8rem; border-radius: 18px; color: white;
      background: linear-gradient(120deg, #172554 0%, #176b87 100%); margin-bottom: 1.2rem; }
    .hero h1 { margin: 0 0 .4rem 0; font-size: 2.1rem; }
    .hero p { margin: 0; color: #dcecf4; font-size: 1rem; }
    .evidence-card { background: white; border: 1px solid #e4eaf1; border-radius: 14px;
      padding: 1rem 1.2rem; margin: .4rem 0 1rem 0; }
    .small-muted { color: #526174; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _safe_text(value: Any, max_length: int = 240) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text = str(value).replace("\x00", " ").strip()
    return text[:max_length]


def get_image_metadata(raw: bytes) -> dict[str, Any]:
    with Image.open(io.BytesIO(raw)) as image:
        result: dict[str, Any] = {
            "format": image.format or "Unknown",
            "width_px": image.width,
            "height_px": image.height,
            "color_mode": image.mode,
        }
        exif_values: dict[str, str] = {}
        try:
            exif = image.getexif()
            names = {tag_id: name for tag_id, name in ExifTags.TAGS.items()}
            for tag_id in (271, 272, 305, 306, 36867, 34853):
                if tag_id not in exif:
                    continue
                name = names.get(tag_id, str(tag_id))
                if tag_id == 34853:
                    exif_values["GPS tags"] = "Present (coordinates not displayed)"
                    continue
                exif_values[name] = _safe_text(exif.get(tag_id))
        except Exception:
            pass
        result["exif"] = exif_values
        result["exif_tags_found"] = len(exif_values)
        return result


def summarize_c2pa(path: Path) -> dict[str, Any]:
    configured = os.environ.get("C2PATOOL_PATH", "c2patool")
    executable = shutil.which(configured)
    if executable is None:
        return {
            "status": "unavailable",
            "message": "C2PA check skipped: c2patool is not installed or not on PATH.",
            "manifest_found": None,
        }

    try:
        completed = subprocess.run(
            [executable, str(path)],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "message": "C2PA inspection exceeded 45 seconds.",
            "manifest_found": None,
        }
    except OSError as exc:
        return {
            "status": "error",
            "message": f"Could not run c2patool: {_safe_text(exc)}",
            "manifest_found": None,
        }

    stdout = completed.stdout.strip()
    try:
        payload = json.loads(stdout) if stdout else {}
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, dict):
        active = payload.get("active_manifest")
        manifests = payload.get("manifests") or {}
        found = bool(active or manifests)
        if not found and completed.returncode == 0:
            return {
                "status": "not_found",
                "message": "No embedded C2PA manifest was reported.",
                "manifest_found": False,
                "validation_issues": [],
            }

        selected = manifests.get(active, {}) if isinstance(manifests, dict) and active else {}
        if not isinstance(selected, dict):
            selected = {}
        validation = payload.get("validation_status") or selected.get("validation_status") or []
        if not isinstance(validation, list):
            validation = [validation]
        validation_issues = [_safe_text(item, 500) for item in validation]
        actions: list[dict[str, str]] = []
        assertions = selected.get("assertions") or []
        if isinstance(assertions, list):
            for assertion in assertions:
                if not isinstance(assertion, dict):
                    continue
                label = str(assertion.get("label", ""))
                data = assertion.get("data")
                if label.endswith("c2pa.actions") and isinstance(data, dict):
                    entries = data.get("actions", [])
                    if isinstance(entries, list):
                        for entry in entries[:20]:
                            if isinstance(entry, dict):
                                actions.append(
                                    {
                                        "action": _safe_text(entry.get("action", "")),
                                        "digital_source_type": _safe_text(
                                            entry.get("digitalSourceType", "")
                                        ),
                                    }
                                )
        status = "manifest_found_with_issues" if validation_issues else "manifest_found"
        message = (
            "A C2PA manifest was found; c2patool reported validation issues."
            if validation_issues
            else "A C2PA manifest was found; no validation issues were reported by c2patool."
        )
        return {
            "status": status,
            "message": message,
            "manifest_found": True,
            "active_manifest": _safe_text(active) if active else None,
            "claim_generator": _safe_text(selected.get("claim_generator", "")) or None,
            "title": _safe_text(selected.get("title", "")) or None,
            "validation_issues": validation_issues,
            "actions": actions,
            "raw_manifest": payload,
        }

    if completed.returncode == 0 and not stdout:
        return {
            "status": "not_found",
            "message": "No C2PA manifest data was returned.",
            "manifest_found": False,
            "validation_issues": [],
        }
    return {
        "status": "error",
        "message": _safe_text(completed.stderr or stdout or "c2patool returned an error."),
        "manifest_found": None,
    }


def get_video_metadata(path: Path) -> tuple[dict[str, Any], list[Image.Image]]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is missing. Install the packages in requirements.txt.") from exc

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("The video could not be opened. Try an MP4 file encoded with H.264.")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    duration = frame_count / fps if fps > 0 else None
    positions = np.linspace(0, max(frame_count - 1, 0), num=min(5, max(frame_count, 1)), dtype=int)
    frames: list[Image.Image] = []
    for position in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
        ok, frame = capture.read()
        if ok and frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
    capture.release()
    return (
        {
            "width_px": width,
            "height_px": height,
            "frame_rate_fps": round(fps, 3) if fps > 0 else None,
            "frame_count": frame_count,
            "duration_seconds": round(duration, 2) if duration is not None else None,
            "frames_sampled_for_review": len(frames),
        },
        frames,
    )


def load_detector_config(config_path: Path) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "input_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "output_type": "logits",
        "fake_index": 1,
        "crop_largest_face": False,
    }
    if not config_path.exists():
        return defaults
    with config_path.open("r", encoding="utf-8") as handle:
        supplied = json.load(handle)
    if not isinstance(supplied, dict):
        raise ValueError("Detector config must be a JSON object.")
    defaults.update(supplied)
    return defaults


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_detector(model_path: Path, config_path: Path):
    """Use a supplied model, or fetch the pinned public PE-Tiny ONNX model once."""
    custom_model_requested = bool(os.environ.get("MEDIA_DETECTOR_MODEL"))
    if model_path.exists():
        config = load_detector_config(config_path)
        source = "pretrained" if config.get("model_id") == PRETRAINED_MODEL_REPO else "local"
        return model_path, config, source
    if custom_model_requested:
        raise FileNotFoundError(f"MEDIA_DETECTOR_MODEL does not exist: {model_path}")

    try:
        from huggingface_hub import hf_hub_download

        downloaded = Path(
            hf_hub_download(
                repo_id=PRETRAINED_MODEL_REPO,
                filename=PRETRAINED_MODEL_FILE,
                revision=PRETRAINED_MODEL_REVISION,
                repo_type="model",
            )
        )
    except Exception as exc:
        raise RuntimeError(
            "The pretrained AI-image model could not be downloaded. Check your internet connection "
            "and confirm huggingface_hub is installed."
        ) from exc

    if sha256_file(downloaded) != PRETRAINED_MODEL_SHA256:
        raise RuntimeError("The downloaded detector failed its SHA-256 integrity check.")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    if downloaded.resolve() != model_path.resolve():
        shutil.copyfile(downloaded, model_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(PRETRAINED_CONFIG, indent=2) + "\n", encoding="utf-8")
    return model_path, dict(PRETRAINED_CONFIG), "pretrained"


@st.cache_resource(show_spinner=False)
def get_onnx_session(model_path: str):
    import onnxruntime as ort

    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def prepare_image(image: Image.Image, config: dict[str, Any]) -> tuple[np.ndarray, bool]:
    image = image.convert("RGB")
    used_face_crop = False
    if config.get("crop_largest_face", False):
        import cv2

        detector_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(str(detector_path))
        rgb = np.asarray(image)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces):
            x, y, width, height = max(faces, key=lambda box: int(box[2]) * int(box[3]))
            image = image.crop((int(x), int(y), int(x + width), int(y + height)))
            used_face_crop = True

    size = int(config.get("input_size", 224))
    if config.get("resize_mode") == "shorter_side_center_crop":
        width, height = image.size
        scale = size / min(width, height)
        resized_width = max(size, int(width * scale))
        resized_height = max(size, int(height * scale))
        image = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
        left = int(round((resized_width - size) / 2.0))
        top = int(round((resized_height - size) / 2.0))
        image = image.crop((left, top, left + size, top + size))
    else:
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.asarray(config.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.asarray(config.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,) or np.any(std == 0):
        raise ValueError("Detector config mean and std must each contain three non-zero values.")
    array = (array - mean.reshape(1, 1, 3)) / std.reshape(1, 1, 3)
    return np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32), used_face_crop


def predict_ai_probability(
    images: list[Image.Image], model_path: Path, config_path: Path, media_type: str
) -> dict[str, Any]:
    try:
        model_path, config, source = resolve_detector(model_path, config_path)
        session = get_onnx_session(str(model_path.resolve()))
        input_info = session.get_inputs()[0]
        probabilities: list[float] = []
        crops_used = 0
        output_type = str(config.get("output_type", "logits")).lower()
        fake_index = int(config.get("fake_index", 1))
        for image in images:
            tensor, used_crop = prepare_image(image, config)
            crops_used += int(used_crop)
            raw_output = np.asarray(session.run(None, {input_info.name: tensor})[0], dtype=np.float64)
            values = raw_output.reshape(raw_output.shape[0], -1)[0]
            if output_type == "probabilities":
                probs = values
            elif len(values) == 1:
                positive = float(1 / (1 + np.exp(-np.clip(values[0], -50, 50))))
                probs = np.asarray([1 - positive, positive])
            else:
                shifted = values - np.max(values)
                exp_values = np.exp(shifted)
                probs = exp_values / exp_values.sum()
            index = 1 if len(probs) == 1 else fake_index
            if len(probs) == 1:
                probability = float(probs[0])
            elif index < 0 or index >= len(probs):
                raise ValueError("fake_index is outside the detector output classes.")
            else:
                probability = float(probs[index])
            probabilities.append(float(np.clip(probability, 0, 1)))
        if not probabilities:
            raise ValueError("No frames were available for model inference.")
        average = float(np.mean(probabilities))
        if source == "pretrained" and media_type == "video":
            if average >= 0.70:
                interpretation = "AI-generated signals found in sampled frames"
            elif average <= 0.30:
                interpretation = "No strong AI-generated signal in sampled frames"
            else:
                interpretation = "Sampled-frame result is inconclusive"
        elif average >= 0.70:
            interpretation = "AI-generated signal detected" if source == "pretrained" else "Model suggests AI-generated or manipulated content"
        elif average <= 0.30:
            interpretation = "No strong AI-generated signal detected" if source == "pretrained" else "Model found no strong AI/manipulation signal"
        else:
            interpretation = "Model result is inconclusive"
        return {
            "status": "available",
            "message": interpretation,
            "mean_ai_or_manipulation_probability": round(average, 5),
            "sample_probabilities": [round(item, 5) for item in probabilities],
            "samples_analyzed": len(probabilities),
            "face_crops_used": crops_used,
            "detector_source": source,
            "detector_name": "PE-Tiny pretrained AI-image detector" if source == "pretrained" else "Local ONNX detector",
            "media_type": media_type,
            "model_file": model_path.name,
            "model_repository": PRETRAINED_MODEL_REPO if source == "pretrained" else None,
            "model_revision": PRETRAINED_MODEL_REVISION if source == "pretrained" else None,
            "model_license": "Apache-2.0" if source == "pretrained" else None,
        }
    except Exception as exc:
        return {
            "status": "error",
            "message": f"The AI detector could not run: {_safe_text(exc)}",
        }


def assess_known_hash(actual_hash: str, reference: str) -> dict[str, Any]:
    value = reference.strip().lower()
    if not value:
        return {"status": "not_provided", "message": "No reference SHA-256 was entered."}
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        return {
            "status": "invalid_reference",
            "message": "Enter a 64-character hexadecimal SHA-256 value.",
        }
    matches = actual_hash.lower() == value
    return {
        "status": "exact_match" if matches else "no_match",
        "message": "Exact byte-for-byte hash match." if matches else "The file does not match that exact SHA-256 value.",
    }


def render_model_result(model_result: dict[str, Any]) -> None:
    if model_result["status"] == "available":
        probability = model_result["mean_ai_or_manipulation_probability"]
        left, right = st.columns([1, 2])
        if model_result.get("detector_source") == "pretrained" and model_result.get("media_type") == "video":
            metric_label = "Mean sampled-frame score"
        elif model_result.get("detector_source") == "pretrained":
            metric_label = "AI-image score"
        else:
            metric_label = "Model score"
        left.metric(metric_label, f"{probability:.1%}")
        right.write(f"**{model_result['message']}**")
        if model_result.get("detector_source") == "pretrained":
            st.caption(
                "Pretrained PE-Tiny model. It is an image classifier; for videos, it scores sampled frames "
                "individually and does not analyze motion or frame-to-frame inconsistencies."
            )
        else:
            st.caption(
                "This is a model estimate, not proof. Its reliability depends on training data, "
                "preprocessing, and performance on media like this file."
            )
        st.progress(probability)
        if model_result.get("detector_source") == "pretrained":
            st.caption(f"Detector: {model_result['detector_name']} · analyzed {model_result['samples_analyzed']} sample(s).")
        else:
            st.caption(
                f"Analyzed {model_result['samples_analyzed']} sample(s); "
                f"face crops used: {model_result['face_crops_used']}."
            )
    elif model_result["status"] == "not_configured":
        st.info(model_result["message"])
        st.markdown(
            "Add a locally trained ONNX model at `models/detector.onnx` and a matching "
            "`models/detector_config.json` to enable this section. See the README."
        )
    else:
        st.warning(model_result["message"])


def analyze_file(
    file_name: str,
    raw: bytes,
    extension: str,
    reference_hash: str,
    source_url: str,
) -> dict[str, Any]:
    sha256 = hashlib.sha256(raw).hexdigest()
    media_type = "image" if extension in IMAGE_EXTENSIONS else "video"
    report: dict[str, Any] = {
        "app": "Media Evidence Review research prototype",
        "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_name": Path(file_name).name,
        "media_type": media_type,
        "file_size_bytes": len(raw),
        "sha256": sha256,
        "reference_hash_comparison": assess_known_hash(sha256, reference_hash),
        "source_url_context_only": source_url.strip() or None,
        "limitations": [
            "No C2PA credential does not prove that media is authentic.",
            "A file hash only identifies an exact byte-for-byte file; it is not a global reverse-search service.",
            "Model output is an estimate and does not establish consent, identity, legality, or intent.",
        ],
    }

    suffix = extension if extension in SUPPORTED_EXTENSIONS else ".bin"
    with tempfile.TemporaryDirectory(prefix="media-review-") as temp_dir:
        temp_path = Path(temp_dir) / f"uploaded_media{suffix}"
        temp_path.write_bytes(raw)
        report["c2pa"] = summarize_c2pa(temp_path)

        if media_type == "image":
            try:
                with Image.open(io.BytesIO(raw)) as image:
                    preview = image.convert("RGB")
                report["metadata"] = get_image_metadata(raw)
                model_images = [preview]
                preview_image = preview
                sampled_frames: list[Image.Image] = []
            except Exception as exc:
                raise ValueError(f"This file could not be decoded as an image: {_safe_text(exc)}") from exc
        else:
            report["metadata"], sampled_frames = get_video_metadata(temp_path)
            model_images = sampled_frames
            preview_image = None

        model_path_raw = os.environ.get("MEDIA_DETECTOR_MODEL", str(DEFAULT_MODEL))
        model_path = Path(model_path_raw).expanduser()
        config_path = Path(os.environ.get("MEDIA_DETECTOR_CONFIG", str(DEFAULT_CONFIG))).expanduser()
        report["ai_detector"] = predict_ai_probability(model_images, model_path, config_path, media_type)
        if media_type == "video" and report["ai_detector"].get("detector_source") == "pretrained":
            report["limitations"].append(
                "The pretrained AI-image model scores sampled video frames independently; it does not detect temporal artifacts."
            )

    report["preview_image"] = preview_image if media_type == "image" else None
    report["sampled_frames"] = sampled_frames if media_type == "video" else []
    return report


def serializable_report(report: dict[str, Any]) -> dict[str, Any]:
    output = {key: value for key, value in report.items() if key not in {"preview_image", "sampled_frames"}}
    c2pa = output.get("c2pa")
    if isinstance(c2pa, dict):
        c2pa.pop("raw_manifest", None)
    return output


with st.sidebar:
    st.markdown("## 🔎 Media Trust Lab")
    st.caption("Research prototype · pretrained detector with optional DFDC fine-tuning")
    st.markdown("---")
    st.markdown("### Checks in this prototype")
    st.markdown(
        "1. SHA-256 file fingerprint\n"
        "2. Optional C2PA Content Credentials\n"
        "3. Image or video metadata\n"
        "4. Local ONNX AI-image detector"
    )
    st.markdown("---")
    st.caption(
        "The app processes the upload on the machine hosting Streamlit. "
        "For personal media, run it locally rather than on a public demo."
    )


st.markdown(
    """
    <div class="hero">
      <h1>Media Evidence Review</h1>
      <p>Inspect provenance, file metadata, and model signals for a photo or video.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "This is a research prototype. A missing credential or low model score cannot prove that media is real. "
    "Technical signals also cannot determine whether a person consented to the media's use."
)
st.caption(
    "The first AI analysis downloads a 12.5 MB pretrained model. Uploaded media is not sent to Hugging Face; "
    "model inference runs on the machine hosting this app. Video scores are frame-level estimates."
)

uploaded = st.file_uploader(
    "Upload an image or video",
    type=[extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS],
    help="Supported: JPG, PNG, WEBP, BMP, TIFF, MP4, MOV, AVI, MKV, WEBM, M4V. Maximum 200 MB.",
)

if uploaded is None:
    st.markdown(
        "<div class='evidence-card'><b>Start an analysis</b><br>"
        "<span class='small-muted'>Choose one media file. The app will compute a hash and inspect "
        "available metadata and provenance.</span></div>",
        unsafe_allow_html=True,
    )
else:
    file_bytes = uploaded.getvalue()
    extension = Path(uploaded.name).suffix.lower()
    current_hash = hashlib.sha256(file_bytes).hexdigest()
    if len(file_bytes) > MAX_FILE_BYTES:
        st.error("This file is larger than 200 MB. Choose a smaller file.")
    elif extension not in SUPPORTED_EXTENSIONS:
        st.error("That file type is not supported.")
    else:
        st.markdown(f"**Selected file:** `{Path(uploaded.name).name}` · {len(file_bytes) / (1024 * 1024):.2f} MB")
        if extension in IMAGE_EXTENSIONS:
            st.image(file_bytes, caption="Uploaded image", width=560)
        else:
            st.video(file_bytes)

        with st.form("analysis_options"):
            reference_hash = st.text_input(
                "Optional: compare with a known SHA-256 hash",
                placeholder="Paste a 64-character SHA-256 value",
            )
            source_url = st.text_input(
                "Optional: where did you find this media?",
                placeholder="Paste a post or article URL for the report",
                help="The app records this URL as context only; it does not fetch or inspect the page.",
            )
            submitted = st.form_submit_button("Analyze media", type="primary", use_container_width=True)

        if submitted:
            try:
                with st.spinner("Inspecting the file and available evidence…"):
                    st.session_state["media_review_report"] = analyze_file(
                        uploaded.name,
                        file_bytes,
                        extension,
                        reference_hash,
                        source_url,
                    )
                    st.session_state["media_review_hash"] = current_hash
            except Exception as exc:
                st.session_state.pop("media_review_report", None)
                st.session_state.pop("media_review_hash", None)
                st.error(_safe_text(exc, 700))

        report = st.session_state.get("media_review_report")
        if report and st.session_state.get("media_review_hash") == current_hash:
            c2pa = report["c2pa"]
            ai = report["ai_detector"]
            st.markdown("---")
            st.subheader("Analysis summary")
            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("SHA-256", report["sha256"][:16] + "…")
            if ai.get("status") == "available":
                if ai.get("detector_source") == "pretrained" and report["media_type"] == "video":
                    metric_label = "Mean frame score"
                elif ai.get("detector_source") == "pretrained":
                    metric_label = "AI-image score"
                else:
                    metric_label = "AI / manipulation score"
                metric2.metric(metric_label, f"{ai['mean_ai_or_manipulation_probability']:.1%}")
            elif ai.get("status") == "error":
                metric2.metric("AI detector", "Unavailable")
            else:
                metric2.metric("AI detector", "Not configured")
            metric3.metric("C2PA credential", "Found" if c2pa.get("manifest_found") else (
                "Not found" if c2pa.get("manifest_found") is False else "Unavailable"
            ))

            tabs = st.tabs(["Evidence overview", "Metadata & provenance", "AI detector"])
            with tabs[0]:
                hash_result = report["reference_hash_comparison"]
                st.markdown("#### File fingerprint")
                st.code(report["sha256"], language="text")
                if hash_result["status"] == "exact_match":
                    st.success(hash_result["message"])
                elif hash_result["status"] == "no_match":
                    st.warning(hash_result["message"])
                elif hash_result["status"] == "invalid_reference":
                    st.error(hash_result["message"])
                else:
                    st.caption(hash_result["message"])
                st.caption("A hash match is exact only; re-encoding or editing the file changes its hash.")

                st.markdown("#### Overall reading")
                if ai.get("status") == "available":
                    st.write(f"**Model:** {ai['message']}.")
                elif ai.get("status") == "error":
                    st.warning(f"**AI detector unavailable:** {ai['message']}")
                else:
                    st.write("**AI classification:** unavailable because no trained detector model is installed.")
                st.write(f"**Provenance:** {c2pa['message']}")
                st.warning(
                    "Treat this as evidence for human review. A C2PA credential describes a signed provenance "
                    "claim; it does not establish consent, truth, or the identity of the person depicted."
                )

            with tabs[1]:
                st.markdown("#### File metadata")
                metadata = report["metadata"]
                st.json(metadata)
                if metadata.get("exif"):
                    st.caption("GPS presence is shown without exposing coordinate values.")
                st.markdown("#### C2PA / Content Credentials")
                if c2pa.get("status") == "unavailable":
                    st.info(c2pa["message"] + " Install c2patool and restart the app to enable this check.")
                elif c2pa.get("manifest_found") is False:
                    st.info(c2pa["message"] + " This does not prove that the file is authentic.")
                elif c2pa.get("manifest_found"):
                    st.write(c2pa["message"])
                    if c2pa.get("claim_generator"):
                        st.write(f"**Claim generator:** {c2pa['claim_generator']}")
                    if c2pa.get("title"):
                        st.write(f"**Manifest title:** {c2pa['title']}")
                    if c2pa.get("actions"):
                        st.markdown("**Recorded actions**")
                        st.dataframe(c2pa["actions"], use_container_width=True, hide_index=True)
                    if c2pa.get("validation_issues"):
                        st.warning("Validation issue(s) were reported.")
                        st.json(c2pa["validation_issues"])
                    with st.expander("View manifest JSON"):
                        st.json(c2pa.get("raw_manifest", {}))
                    st.caption(
                        "Manifest validation checks integrity signals. Unless a trust list is configured, "
                        "the app does not establish that the signer is a trusted publisher."
                    )
                else:
                    st.warning(c2pa["message"])

            with tabs[2]:
                render_model_result(ai)
                if report["media_type"] == "video" and report.get("sampled_frames"):
                    st.markdown("#### Frames sampled")
                    st.image(
                        report["sampled_frames"],
                        caption=[f"Sample {index + 1}" for index in range(len(report["sampled_frames"]))],
                        use_container_width=True,
                    )

            json_bytes = json.dumps(serializable_report(report), indent=2, ensure_ascii=False).encode("utf-8")
            st.download_button(
                "Download analysis report (JSON)",
                data=json_bytes,
                file_name=f"{Path(uploaded.name).stem}_media_review.json",
                mime="application/json",
            )

st.markdown("---")
st.caption(
    "Research workflow: upload → fingerprint → inspect Content Credentials → review metadata → "
    "run an optional locally hosted detector → human review."
)
