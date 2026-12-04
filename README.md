# Media Evidence Review — Streamlit research prototype

This app is a prototype for the research project **“Unauthorized Use of AI-Generated Images and Videos on Social Media: Privacy, Consent, and Digital Identity Misuse.”** Its workflow follows the project report: inspect media, record a SHA-256 fingerprint, look for signed provenance, examine metadata, and optionally run a detector trained for the project.

## Run locally

Use Python 3.10 or newer. From this folder, run:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The browser opens the app on your computer. Supported files are JPG, JPEG, PNG, WEBP, BMP, TIFF, MP4, MOV, AVI, MKV, WEBM, and M4V. The upload limit is 200 MB.

## What it checks

- **SHA-256:** creates a fingerprint for the exact uploaded bytes. You can compare it with a SHA-256 value you already have. This is not a reverse-image search or a global hash database.
- **C2PA Content Credentials:** if `c2patool` is installed and available on `PATH`, the app asks it to inspect the uploaded file. Set `C2PATOOL_PATH` if the executable has a different location. C2PA data may be absent; absence does not mean the file is authentic. A signed provenance claim does not prove consent or truth.
- **Metadata:** displays basic image or video properties and selected EXIF fields. GPS values are not shown. Metadata can be removed or changed, so it is not conclusive proof.
- **Optional AI detector:** runs a local ONNX model if one is supplied. The starter package intentionally has no model weights, so it does not invent a classification or percentage. Without a model, the app still demonstrates the provenance, fingerprint, and metadata parts of the project.
- **News/post URL:** an optional URL is recorded in the downloadable report as context. The app does not fetch or inspect that page.

## Add a trained model

The app looks for `models/detector.onnx`. You can instead set `MEDIA_DETECTOR_MODEL` to another local model path. The model must accept one float32 image tensor shaped `[1, 3, size, size]` in RGB order. The default preprocessing resizes to 224×224, scales pixels to 0–1, then applies ImageNet mean and standard deviation.

Copy `models/detector_config.example.json` to `models/detector_config.json` and set values that exactly match the model. The expected output is either one binary logit (positive means AI/manipulated) or a two-class output (default `fake_index: 1`). Set `output_type` to `probabilities` only if the model already outputs class probabilities. Set `crop_largest_face` to `true` only if the model was trained with the same face-crop preprocessing.

For video, the app samples up to five frames across the clip and reports the mean model score. Train and evaluate using the same frame sampling and preprocessing. Before presenting detector scores as evidence, evaluate the model on a held-out set and report precision, recall, F1, and false-positive/false-negative rates. A score is a model estimate, not proof.

## C2PA setup

Install the official `c2patool` binary for your operating system from the [C2PA open-source tools documentation](https://opensource.contentauthenticity.org/docs/c2patool/docs/usage/). The app reads the tool's JSON output. Trusting who signed a credential can require trust-list configuration; a manifest alone does not establish that the signer is an authorized or trusted publisher.

## Privacy

The app does not send media to an AI API. It processes the upload on the machine running Streamlit and writes a temporary file only while inspecting C2PA credentials or video frames; the temporary directory is removed after analysis. If you deploy the app publicly, uploads are processed on that host. Do not upload sensitive personal media to a public deployment.

## Project fit and limitation

The project report selected the Deepfake Detection Challenge (DFDC) dataset for supervised model development. This package provides the Streamlit analysis interface, but it does not contain the DFDC data or a trained model. Add the group's evaluated model before using the app to show an AI/manipulation score.
