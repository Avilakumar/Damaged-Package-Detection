import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from src.config import MODEL_DIR, REPORT_DIR, FIGURE_DIR, CLASS_NAMES
from src.data_loader import make_datasets

def evaluate_one(name, kind):
    path = MODEL_DIR / f"{name}.keras"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; train the model first.")
    _, _, test = make_datasets(kind)
    model = tf.keras.models.load_model(path)
    truth = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test])
    pred = np.argmax(model.predict(test, verbose=1), axis=1)
    report = classification_report(truth, pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    (REPORT_DIR / f"{name}_classification_report.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(report).transpose().to_csv(REPORT_DIR / f"{name}_classification_report.csv")
    cm = confusion_matrix(truth, pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm)
    ax.set_xticks(range(2), CLASS_NAMES); ax.set_yticks(range(2), CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion Matrix: {name}")
    for i in range(2):
        for j in range(2): ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / f"{name}_confusion_matrix.png", dpi=150); plt.close(fig)
    return {"model": name, "accuracy": accuracy_score(truth, pred),
            "precision_macro": precision_score(truth, pred, average="macro", zero_division=0),
            "recall_macro": recall_score(truth, pred, average="macro", zero_division=0),
            "f1_macro": f1_score(truth, pred, average="macro", zero_division=0),
            "test_images": len(truth)}

if __name__ == "__main__":
    results = [evaluate_one("cnn_model", "cnn"), evaluate_one("mobilenetv2_model", "mobilenet")]
    df = pd.DataFrame(results)
    df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    ax = df.set_index("model")[["accuracy", "precision_macro", "recall_macro", "f1_macro"]].plot(kind="bar", ylim=(0, 1), figsize=(8, 4))
    ax.set_ylabel("Score"); ax.set_title("CNN vs MobileNetV2")
    fig = ax.get_figure(); fig.tight_layout(); fig.savefig(FIGURE_DIR / "model_comparison.png", dpi=150); plt.close(fig)
    print(df.to_string(index=False))
