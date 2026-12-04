# Media Evidence Review — Streamlit research prototype

This app is a prototype for the research project **“Unauthorized Use of AI-Generated Images and Videos on Social Media: Privacy, Consent, and Digital Identity Misuse.”** It inspects media, records a SHA-256 fingerprint, checks signed provenance and metadata, and runs an AI-image detector locally.

## Run locally

Use Python 3.10 or newer. From this folder, run:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
streamlit run app.py
```

The browser opens the app on your computer. Supported files are JPG, JPEG, PNG, WEBP, BMP, TIFF, MP4, MOV, AVI, MKV, WEBM, and M4V. The upload limit is 200 MB.

## What it checks

- **SHA-256:** creates a fingerprint for the exact uploaded bytes. You can compare it with a SHA-256 value you already have. This is not a reverse-image search or a global hash database.
- **C2PA Content Credentials:** if `c2patool` is installed and available on `PATH`, the app asks it to inspect the uploaded file. Set `C2PATOOL_PATH` if the executable has a different location. C2PA data may be absent; absence does not mean the file is authentic. A signed provenance claim does not prove consent or truth.
- **Metadata:** displays basic image or video properties and selected EXIF fields. GPS values are not shown. Metadata can be removed or changed, so it is not conclusive proof.
- **AI-image detector:** on first analysis, the app downloads the 12.5 MB `pe_tiny` ONNX model from [Deckard618/imdet](https://huggingface.co/Deckard618/imdet) at a pinned revision, verifies its SHA-256, and saves it as `models/detector.onnx`. Later inference runs locally. The model is licensed under Apache 2.0; its [model card](https://huggingface.co/Deckard618/imdet) describes its face-focused training data and limitations. It can be wrong and its score is not proof.
- **Video:** the image detector scores up to five sampled frames separately and averages the scores. It does not analyze motion or frame-to-frame inconsistencies, so it is not a dedicated temporal deepfake detector.
- **News/post URL:** an optional URL is recorded in the downloadable report as context. The app does not fetch or inspect that page.

## Optional: train a project-specific model from DFDC

You do not need DFDC to run the app. The package includes `train_detector.py` if you want to replace the pretrained image model with a model fine-tuned on your research data. Training will overwrite `models/detector.onnx` and its config.

1. Download the DFDC data from the [Kaggle competition page](https://www.kaggle.com/competitions/deepfake-detection-challenge/data) and extract it. Keep each `metadata.json` beside the videos it describes. The script searches subfolders for metadata files.
2. From the project folder, install the training dependencies:

   ```bash
   python3 -m pip install -r requirements-train.txt
   ```

3. Run a small first training job. Replace the path with the folder where you extracted DFDC:

   ```bash
   python3 train_detector.py --data "/path/to/extracted/dfdc" --max-videos-per-class 300 --frames-per-video 1 --epochs 3
   ```

   The first run uses ImageNet initialization weights and may download them. Add `--from-scratch` to skip that download, though training from scratch may perform worse.

When training finishes, the script creates `models/detector.onnx`, `models/detector_config.json`, and `models/detector_checkpoint.pth`. It holds videos with the same `original` source in the same train or validation split. It prints validation accuracy, fake precision, and fake recall. Evaluate the finished model on a separate held-out test set before treating its scores as reliable.

Training also creates `.dfdc_training_cache/` with sampled frames. That folder can become large; you can remove it after training and keep the model and checkpoint.

## Use another local model

The app looks for `models/detector.onnx`. You can instead set `MEDIA_DETECTOR_MODEL` to another local model path. For a custom model, set `MEDIA_DETECTOR_CONFIG` to a JSON config matching its input. The model must accept one float32 image tensor shaped `[1, 3, size, size]` in RGB order.

For a custom model, set `input_size`, `mean`, `std`, `output_type`, and `fake_index` to match its training. The expected output is either one binary logit or a two-class output. Set `crop_largest_face` to `true` only if the model was trained with the same face-crop preprocessing.

For video, the app samples up to five frames across the clip and reports the mean model score. Train and evaluate using the same frame sampling and preprocessing. Before presenting detector scores as evidence, evaluate the model on a held-out set and report precision, recall, F1, and false-positive/false-negative rates. A score is a model estimate, not proof.

## C2PA setup

Install the official `c2patool` binary for your operating system from the [C2PA open-source tools documentation](https://opensource.contentauthenticity.org/docs/c2patool/docs/usage/). The app reads the tool's JSON output. Trusting who signed a credential can require trust-list configuration; a manifest alone does not establish that the signer is an authorized or trusted publisher.

## Privacy

The app downloads the detector model from Hugging Face on first use; it does not send uploaded media there. It processes the upload on the machine running Streamlit and writes a temporary file only while inspecting C2PA credentials or video frames; the temporary directory is removed after analysis. If you deploy the app publicly, uploads are processed on that host. Do not upload sensitive personal media to a public deployment.

## Project fit and limitation

The default detector is a third-party pretrained image model, not a model trained by the group on DFDC. DFDC fine-tuning is optional and is provided as a separate script. In either case, detector scores should be evaluated against held-out data and presented as uncertain evidence for human review.
