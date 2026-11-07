import numpy as np

class LogisticsRegression:
    def __init__(self, epoch: int, lr: float, threshold: float = 0.5):
        self.epoch = epoch
        self.lr = lr
        self.threshold = threshold
        self.w = None
        self.b = 0.0
        self.losses = []

    def loss_fn(self, y: np.ndarray, y_hat: np.ndarray) -> float:
        y_hat = np.clip(y_hat, 1e-15, 1 - 1e-15)
        loss = y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)
        return float(-loss.mean())

    def fit(self, X: np.ndarray, y: np.ndarray):
        N, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        self.losses = []

        for _ in range(self.epoch):
            y_hat = self.predict(X)
            delta_y = y_hat - y

            gradient = X.T @ delta_y
            self.w = self.w - (self.lr / N) * gradient
            self.b = self.b - self.lr * delta_y.mean()

            loss = self.loss_fn(y, y_hat)
            self.losses.append(loss)

        return self

    def sigmoid(self, z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-z))

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.w + self.b
        return self.sigmoid(z)

    def predict_label(self, X: np.ndarray) -> np.ndarray:
        y_hat = self.predict(X)
        return (y_hat >= self.threshold).astype(int)
