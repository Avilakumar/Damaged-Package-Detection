import subprocess, sys

steps = [
    ("Create dataset splits", [sys.executable, "-m", "src.preprocessing"]),
    ("Train CNN", [sys.executable, "-m", "src.train_cnn"]),
    ("Train MobileNetV2", [sys.executable, "-m", "src.train_mobilenet"]),
    ("Evaluate models", [sys.executable, "-m", "src.evaluate"]),
]
if __name__ == "__main__":
    for title, command in steps:
        print(f"\n{'=' * 60}\n{title}\n{'=' * 60}", flush=True)
        subprocess.run(command, check=True)
    print("\nWorkflow complete. Launch: streamlit run app/streamlit_app.py")
