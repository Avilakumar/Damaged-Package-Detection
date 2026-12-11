import tensorflow as tf
from src.config import PROCESSED_DIR, IMAGE_SIZE, BATCH_SIZE, SEED

def make_datasets(model_type="cnn"):
    common = dict(image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
                  label_mode="categorical", class_names=["damaged", "intact"])
    dirs = {s: PROCESSED_DIR / s for s in ("train", "validation", "test")}
    if not all(p.is_dir() for p in dirs.values()):
        raise FileNotFoundError("Run `python -m src.preprocessing` first.")
    train = tf.keras.utils.image_dataset_from_directory(
        dirs["train"], shuffle=True, seed=SEED, **common)
    val = tf.keras.utils.image_dataset_from_directory(dirs["validation"], shuffle=False, **common)
    test = tf.keras.utils.image_dataset_from_directory(dirs["test"], shuffle=False, **common)
    autotune = tf.data.AUTOTUNE
    # Both models receive raw 0-255 image tensors. CNN rescales internally;
    # MobileNetV2 applies preprocess_input inside its model graph.
    return train.prefetch(autotune), val.prefetch(autotune), test.prefetch(autotune)
