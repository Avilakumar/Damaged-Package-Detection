from src.config import EPOCHS_MOBILENET
from src.data_loader import make_datasets
from src.models import build_mobilenet
from src.training import train_model

if __name__ == "__main__":
    train, val, _ = make_datasets("mobilenet")
    model = build_mobilenet()
    model.summary()
    print("Saved:", train_model(model, train, val, "mobilenetv2_model", EPOCHS_MOBILENET))
