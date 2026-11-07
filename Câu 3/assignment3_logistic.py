from pathlib import Path
import idx2numpy
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

def load_mnist(folder: Path, prefix: str):
    images = idx2numpy.convert_from_file(str(folder / f"{prefix}-images-idx3-ubyte"))
    labels = idx2numpy.convert_from_file(str(folder / f"{prefix}-labels-idx1-ubyte"))
    mask = np.isin(labels, [0, 1])
    images, labels = images[mask], labels[mask]
    images = images.reshape(len(images), -1)
    return images / 255.0, labels

def evaluate(y: np.ndarray, predicted_labels: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted_labels, average="binary", zero_division=0
    )
    return {"precision": precision, "recall": recall, "f1": f1}

data_dir = Path(__file__).resolve().parent / "data"
X_train, y_train = load_mnist(data_dir, "train")
X_test, y_test = load_mnist(data_dir, "t10k")

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predicted_labels = model.predict(X_test)
metrics = evaluate(y_test, predicted_labels)
for name, value in metrics.items():
    print(f"{name}: {value}")
