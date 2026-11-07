from pathlib import Path
import idx2numpy
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

def load_mnist(folder: Path, prefix: str):
    images = idx2numpy.convert_from_file(str(folder / f"{prefix}-images-idx3-ubyte"))
    labels = idx2numpy.convert_from_file(str(folder / f"{prefix}-labels-idx1-ubyte"))
    return images.reshape(len(images), -1), labels

def evaluate(y: np.ndarray, predicted_labels: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted_labels, average="macro", zero_division=0
    )
    return {"precision": precision, "recall": recall, "f1": f1}

data_dir = Path(__file__).resolve().parent / "data"
X_train, y_train = load_mnist(data_dir, "train")
X_test, y_test = load_mnist(data_dir, "t10k")

mean, std = X_train.mean(), X_train.std()
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predicted_labels = model.predict(X_test)
metrics = evaluate(y_test, predicted_labels)
for name, value in metrics.items():
    print(f"{name}: {value}")
