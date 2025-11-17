# real-vs-ai: Image Authenticity Detection (Real vs AI Generated)

"""
Copilot Header: This README explains setup, training, inference, Streamlit UI, FastAPI API, Docker usage, CI, and development tips for the real-vs-ai repository.
"""

## Overview
This project provides an end-to-end system to classify images as either real (photographic) or AI-generated (synthetic). It includes:
- TensorFlow/Keras transfer learning (EfficientNetB0 default, MobileNetV2 fallback)
- Dataset pipeline using `image_dataset_from_directory`
- Grad-CAM explainability utilities
- Command line training & inference scripts
- Streamlit UI for interactive upload and visualization (with Grad-CAM overlay)
- FastAPI endpoint `/verify` for JSON-based programmatic verification
- Dockerfile for containerized Streamlit deployment
- GitHub Actions CI (lint + tests + smoke inference CLI)
- Synthetic dummy dataset generator for quick local experimentation

Default image size: 224x224x3. Output classes: `real`, `ai`.

## Repository Structure
```
real-vs-ai/
├── README.md
├── requirements.txt
├── .gitignore
├── Dockerfile
├── .github/workflows/ci.yml
├── dataset/                # Place data here (ignored by git)
├── saved_models/           # Trained models (.h5) (ignored by git)
├── src/
│   ├── train.py            # Training script
│   ├── inference.py        # CLI inference & helper
│   ├── explainability.py   # Grad-CAM implementation
│   ├── data_utils.py       # Dataset building & class weights
│   ├── model_utils.py      # Model creation & fine-tuning helpers
│   ├── app_streamlit.py    # Streamlit UI
│   ├── app_fastapi.py      # FastAPI app
│   ├── generate_dummy_dataset.py # Synthetic dataset creator
│   ├── download_dataset.py # Kaggle download helper
│   ├── utils.py            # Misc helpers
│   └── __init__.py
├── tests/                  # Pytest unit tests
└── .env.example            # Environment variable template
```

## Python & Virtual Environment Setup
Requires Python 3.10+.
```
python3 -m venv .venv
source .venv/bin/activate  # On macOS/Linux
# On Windows: .venv\\Scripts\\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Obtaining a Dataset
You need two subdirectories each containing images:
```
dataset/real/ ...images...
dataset/ai/   ...images...
```

### Option A: Kaggle (Optional)
1. Put your Kaggle API credentials into `.env` or `~/.kaggle/kaggle.json`.
2. Example (replace with actual dataset slug):
```
python src/download_dataset.py --kaggle --slug some-user/real-vs-ai-images
```
This downloads and unzips into `dataset/`.

### Option B: Manual
Manually place images into the directory structure above.

### Option C: Dummy Synthetic Dataset (Fast)
Generate a tiny synthetic dataset (~100 images) for quick tests:
```
python src/generate_dummy_dataset.py --out dataset/dummy --n 50
```
Then train using `dataset/dummy`.

## Training
Train (default uses EfficientNetB0):
```
python src/train.py --data dataset/dummy --epochs 1 --batch 8 --backbone EfficientNetB0
```
Outputs model to `saved_models/model.h5` by default.
Fine-tuning example (after initial training):
```
python src/train.py --data dataset/dummy --epochs 3 --finetune_layers 20 --finetune_epochs 2
```

## Inference (CLI)
Predict one or more images:
```
python src/inference.py --images path/to/image1.jpg path/to/image2.png
```
Help:
```
python -m src.inference --help
```

## Streamlit UI
Run interactive app:
```
streamlit run src/app_streamlit.py
# or via python -m streamlit run src/app_streamlit.py
```
Then open http://localhost:8501.

### 🚀 To run Streamlit safely on macOS:
```
python streamlit_start.py
```

## FastAPI Service
Start API server:
```
uvicorn src.app_fastapi:app --host 0.0.0.0 --port 8000
```
Test with curl:
```
curl -X POST -F "file=@path/to/image.jpg" http://localhost:8000/verify
```
Response JSON example:
```
{ "label": "real", "confidence": 0.87, "all": {"real": 0.87, "ai": 0.13} }
```

## Grad-CAM Explainability
The Streamlit app automatically shows a Grad-CAM overlay. You can also generate heatmaps programmatically via functions in `explainability.py`.

## Docker Usage
Build image:
```
docker build -t real-vs-ai:latest .
```
Run container (Streamlit on 8501):
```
docker run --rm -p 8501:8501 real-vs-ai:latest
```

## Running Tests & Lint
Generate dummy dataset first (tests rely on it):
```
python src/generate_dummy_dataset.py --out dataset/dummy --n 10
pytest -q
flake8 src tests
```

## Continuous Integration (CI)
GitHub Actions workflow `.github/workflows/ci.yml` runs on push: installs requirements, generates dummy dataset, runs tests & flake8, then performs a smoke CLI inference help command.

## Environment Variables
Copy `.env.example` to `.env` and fill in if using Kaggle:
```
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_key
```

## GPU Note
TensorFlow CPU is sufficient for basic experiments and CI. For faster training on large datasets, install a compatible TensorFlow GPU build and NVIDIA drivers (outside scope here). The code will automatically use GPU if available.

## Reproducibility
Seed values are set in code (`seed=42`) for dataset splits. Model weight initialization still has inherent stochasticity unless additional environment controls are applied.

## Troubleshooting
- If model not found at inference time, a new untrained model is instantiated (predictions will be random) and a warning is logged.
- Ensure image modes convert to RGB.
- Large datasets: adjust `--batch` and consider enabling `--cache` (extend code) for performance.

## License
Educational/demo code. Review dataset licenses separately.

## Quick Start Checklist
1. Create virtual environment & install requirements.
2. Generate dummy dataset.
3. Train for 1 epoch.
4. Run Streamlit and test upload.
5. Run FastAPI and test with curl.
See command block at end of response.

---
Happy experimenting!
