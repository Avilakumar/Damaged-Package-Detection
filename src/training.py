import json
import matplotlib.pyplot as plt
import tensorflow as tf
from src.config import MODEL_DIR, FIGURE_DIR

def train_model(model, train_ds, val_ds, name, epochs):
    path = MODEL_DIR / f"{name}.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    model.save(path)
    values = {k: [float(x) for x in v] for k, v in history.history.items()}
    (MODEL_DIR / f"{name}_history.json").write_text(json.dumps(values, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
        ax.plot(values.get(metric, []), label="Train")
        ax.plot(values.get("val_" + metric, []), label="Validation")
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURE_DIR / f"{name}_curves.png", dpi=150); plt.close(fig)
    return path
