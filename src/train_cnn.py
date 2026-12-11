from src.config import EPOCHS_CNN
from src.data_loader import make_datasets
from src.models import build_cnn
from src.training import train_model

if __name__ == "__main__":
    train, val, _ = make_datasets("cnn")
    model = build_cnn()
    model.summary()
    print("Saved:", train_model(model, train, val, "cnn_model", EPOCHS_CNN))
