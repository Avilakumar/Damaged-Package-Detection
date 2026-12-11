# 📦 Damaged Package Detection

A deep-learning image classification project that identifies whether a package is **damaged** or **intact** using a custom Convolutional Neural Network (CNN) and MobileNetV2 transfer learning.

The project includes data preprocessing, model training, performance evaluation, explainability using Grad-CAM, and an interactive Streamlit dashboard for image-based predictions.

## 🚀 Project Overview

Damaged packages can affect customer satisfaction, product safety, and logistics operations. This project explores how deep learning can help automatically classify package images based on their visible condition.

Two models are implemented and evaluated:

- **Custom CNN:** A convolutional neural network built from scratch.
- **MobileNetV2:** A pretrained model using transfer learning with ImageNet weights.

The models classify images into two categories:

- Damaged
- Intact

## 🧠 Model Performance

Both models were evaluated on the same test dataset of 95 images.

| Evaluation metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 67.37% | **90.53%** |
| Correct predictions | 64 | 86 |
| Test images | 95 | 95 |

**Result:** MobileNetV2 achieved higher test accuracy than the custom CNN in this experiment.

These results are preliminary because the dataset is relatively small. They should not be interpreted as production-level performance.

## 🛠️ Technologies Used

- Python 3.11
- TensorFlow / Keras
- MobileNetV2
- NumPy and Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Pillow
- Git and GitHub

## 📂 Project Structure

```text
Damaged-Package-Detection/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── processed/
│
├── models/
│   ├── cnn_model.keras
│   └── mobilenetv2_model.keras
│
├── notebook/
│   └── Source-code.ipynb
│
├── reports/
│   └── figures/
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── gradcam.py
│   ├── models.py
│   ├── preprocessing.py
│   ├── train_cnn.py
│   ├── train_mobilenet.py
│   └── training.py
│
├── tests/
│   └── test_config.py
│
├── requirements.txt
├── run_all.py
└── README.md
```

## 📊 Dataset

The project uses a dataset containing package images organized into two classes:

- `damaged/`
- `intact/`

The original dataset contains 628 images and is stored separately from the source-code repository.

The preprocessing pipeline creates a stratified split:

| Dataset split | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

A fixed random seed is used for reproducibility.

### Dataset location

The project expects the dataset directory to contain the two class folders:

```text
damaged-and-intact-packages/
├── damaged/
└── intact/
```

Set the dataset location using an environment variable if necessary:

```bash
export PACKAGE_DATASET_DIR="$HOME/Documents/Damaged-Package-Detection/damaged-and-intact-packages"
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/Avilakumar/Damaged-Package-Detection.git
cd Damaged-Package-Detection
```

### 2. Create and activate a virtual environment

For macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the dataset path

```bash
export PACKAGE_DATASET_DIR="$HOME/Documents/Damaged-Package-Detection/damaged-and-intact-packages"
```

Change the path if your dataset is stored elsewhere.

## ▶️ Run the Project

To execute the complete workflow:

```bash
python run_all.py
```

This workflow performs:

1. Dataset preprocessing and splitting.
2. Custom CNN training.
3. MobileNetV2 transfer learning.
4. Model evaluation on the test dataset.
5. Generation of classification reports and confusion matrices.
6. Generation of training curves and model comparison charts.

The first MobileNetV2 training run may download pretrained ImageNet weights, requiring an internet connection.

**Note:** Running this command trains the models again and may replace existing model files.

## Streamlit Application

The project includes an interactive Streamlit dashboard for testing trained package-classification models.

### Dashboard Features

- Select between the custom CNN and MobileNetV2 models.
- Upload package images in JPG, JPEG, PNG, or WEBP format.
- Preview the uploaded image before prediction.
- Classify packages as **Damaged** or **Intact**.
- Display prediction confidence and class probability distribution.
- View prediction history during the current app session.
- Clear prediction history when required.

### Run the Application

Activate the virtual environment and run:

```bash
streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal (usually `http://localhost:8501`).

### Application Testing

Both CNN and MobileNetV2 have been tested through the Streamlit interface using uploaded package images.

The application displays the predicted class, confidence score, and probability distribution for each prediction.

*Note: Individual image predictions demonstrate application functionality. They should not be confused with overall test-set evaluation metrics.*

## Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report

The evaluation results are saved in the `reports/` directory. The test-set metrics provide a more reliable comparison of model performance than individual uploaded-image predictions.

## 🔍 Grad-CAM Explainability

The project also includes an optional Grad-CAM visualization for understanding which image regions influence the CNN prediction.

```bash
python -m src.gradcam --image "/absolute/path/to/package.jpg"
```

The current Grad-CAM implementation supports the custom CNN model.

## 📊 Generated Outputs

The project generates evaluation reports, performance visualizations, and comparison tables.

### 1. Figures (`reports/figures/`)

- CNN training accuracy and loss curves.
- MobileNetV2 training accuracy and loss curves.
- Confusion matrices for both models.
- CNN vs. MobileNetV2 comparison chart.
- Grad-CAM visualization.
- Dataset preprocessing and error analysis visualizations.

### 2. Tables (`reports/tables/`)

- Classification report.
- CNN performance metrics.
- MobileNetV2 performance metrics.
- CNN vs. MobileNetV2 comparison.
- Dataset description.
- Dataset split information.
- Model hyperparameters.

## 🖥️ Streamlit Dashboard

The project includes an interactive Streamlit application for package-condition classification.

### Main Dashboard
![Streamlit Dashboard](screenshots/dashboard.png)

### Damaged Package Prediction
![Damaged Package Prediction](screenshots/damaged_prediction.png)

### Intact Package Prediction
![Intact Package Prediction](screenshots/intact_prediction.png)

### Prediction History
![Prediction History](screenshots/prediction_history.png)
### 3. Evaluation Reports (`reports/`)

- Classification reports in CSV and JSON formats.
- Model comparison results in CSV format.

All generated outputs are organized in the `reports/` directory.

## ⚠️ Limitations

- The dataset is relatively small, containing 628 original images.
- Evaluation results may vary with different data splits.
- Prediction confidence is not a guarantee of correct classification.
- Grad-CAM currently supports the custom CNN model.
- This project is an educational prototype, not a certified parcel-inspection system.

## 🔮 Future Improvements

- Expand the dataset with more package conditions and damage types.
- Apply additional data augmentation.
- Experiment with fine-tuning pretrained models.
- Improve model generalization through broader evaluation.
- Deploy the application as a publicly accessible web service.

## 👩‍💻 Author

**Avila Kumar**

Master's Student in Data Science

University of Europe for Applied Sciences, Germany

GitHub: [Avilakumar](https://github.com/Avilakumar)

---

*Developed as a deep-learning project exploring image classification and transfer learning for automated package-condition detection.*