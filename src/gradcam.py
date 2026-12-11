"""Generate a Grad-CAM visualization for the custom CNN model."""
import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
from src.config import MODEL_DIR, FIGURE_DIR, IMAGE_SIZE, CLASS_NAMES


def generate_gradcam(model, image_batch):
    conv_layers = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]
    if not conv_layers:
        raise ValueError("No Conv2D layer found. This script currently supports cnn_model.")
    last_conv = conv_layers[-1]
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[last_conv.output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_batch, training=False)
        class_index = tf.argmax(predictions[0])
        class_score = predictions[:, class_index]
    gradients = tape.gradient(class_score, conv_outputs)
    if gradients is None:
        raise RuntimeError("Unable to calculate gradients for Grad-CAM.")
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(class_index.numpy()), predictions.numpy()[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to a package image")
    args = parser.parse_args()

    model_path = MODEL_DIR / "cnn_model.keras"
    if not model_path.exists():
        raise FileNotFoundError("Train the CNN first: python -m src.train_cnn")
    image = Image.open(args.image).convert("RGB")
    resized = image.resize(IMAGE_SIZE)
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    heatmap, class_index, probabilities = generate_gradcam(
        tf.keras.models.load_model(model_path), batch
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(resized)
    axes[0].set_title("Input image")
    axes[1].imshow(resized)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.45)
    axes[1].set_title(f"Grad-CAM: {CLASS_NAMES[class_index]}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    output = FIGURE_DIR / "gradcam_cnn.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print("Probabilities:", dict(zip(CLASS_NAMES, probabilities.tolist())))
    print("Grad-CAM saved:", output)


if __name__ == "__main__":
    main()
