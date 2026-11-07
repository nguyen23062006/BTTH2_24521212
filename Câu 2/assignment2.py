from pathlib import Path
import idx2numpy
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import OneHotEncoder
from softmax_regression import SoftmaxRegression

def load_mnist(folder: Path, prefix: str):
    images = idx2numpy.convert_from_file(str(folder / f"{prefix}-images-idx3-ubyte"))
    labels = idx2numpy.convert_from_file(str(folder / f"{prefix}-labels-idx1-ubyte"))
    return images.reshape(len(images), -1), labels

def evaluate(y: np.ndarray, predicted_labels: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(y, predicted_labels, average="macro", zero_division=0)
    return {"precision": precision, "recall": recall, "f1": f1}

data_dir = Path(__file__).resolve().parent / "data"
X_train, y_train = load_mnist(data_dir, "train")
X_test, y_test = load_mnist(data_dir, "t10k")

mean, std = X_train.mean(), X_train.std()
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

encoder = OneHotEncoder(sparse_output=False)
encoded_train_labels = encoder.fit_transform(y_train.reshape(-1, 1))

model = SoftmaxRegression(epoch=500, lr=0.01)
model.fit(X_train, encoded_train_labels)

y_hat = model.predict(X_test)
predicted_labels = np.argmax(y_hat, axis=1)
metrics = evaluate(y_test, predicted_labels)
for name, value in metrics.items():
    print(f"{name}: {value}")

plt.plot(range(1, len(model.losses) + 1), model.losses)
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy loss")
plt.title("Training loss - MNIST 0-9")
plt.show()
