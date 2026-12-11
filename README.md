# Damaged Package Detection

A TensorFlow project to classify package images as **damaged** or **intact** using a custom CNN and MobileNetV2 transfer learning, evaluate both models, and provide a Streamlit prediction app.

## Dataset location

The project expects the original dataset outside this repository:

```text
Documents/
├── Damaged-Package-Detection/
│   └── damaged-and-intact-packages/
│       ├── damaged/
│       └── intact/
└── Damaged-Package-Detection-github/
```

The path is configured in `src/config.py`. If your dataset is elsewhere, set the environment variable to the folder that directly contains `damaged` and `intact`:

```bash
export PACKAGE_DATASET_DIR="$HOME/Documents/Damaged-Package-Detection/damaged-and-intact-packages"
```

## Setup (Apple Silicon Mac, Python 3.11)

From the repository root:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Full workflow

```bash
python run_all.py
```

This creates a reproducible stratified 70/15/15 train/validation/test split, trains the CNN, trains MobileNetV2, evaluates both on the same test split, and saves classification reports, confusion matrices, training curves and a comparison chart.

The first MobileNetV2 run downloads ImageNet pretrained weights, so an internet connection is required. Training time depends on your Mac and may take a while.

## Optional Grad-CAM explainability

After the CNN has been trained, generate a Grad-CAM heatmap for an image:

```bash
python -m src.gradcam --image "/absolute/path/to/package.jpg"
```

This script currently supports the custom CNN model. It is an optional visualization, separate from training and evaluation.

## Launch the app

After training:

```bash
streamlit run app/streamlit_app.py
```

## Main outputs

- `models/cnn_model.keras`
- `models/mobilenetv2_model.keras`
- `reports/model_comparison.csv`
- `reports/*classification_report.csv`
- `reports/figures/`

Generated splits and model weights are excluded from Git by `.gitignore`. Back up trained model files separately if you need to keep them.

## Notes and limitations

- The dataset itself is not included in this source-code bundle; keep your 628 original images locally.
- The scripts expect class folders named exactly `damaged` and `intact`.
- This is an educational prototype, not a certified parcel-inspection system.
- With a dataset of 628 images, evaluation results are preliminary and should not be treated as production-level performance.
