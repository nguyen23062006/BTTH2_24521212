import numpy as np

class SoftmaxRegression:
    def __init__(self, epoch: int, lr: float):
        self.epoch = epoch
        self.lr = lr
        self.w = None
        self.b = None
        self.losses = []

    def loss_fn(self, y: np.ndarray, y_hat: np.ndarray) -> float:
        y_hat = np.clip(y_hat, 1e-15, 1.0)
        loss = (y * np.log(y_hat)).sum(axis=1)
        return float(-loss.mean())

    def fit(self, X: np.ndarray, y: np.ndarray):
        N, d = X.shape
        k = y.shape[1]
        self.w = np.zeros((d, k))
        self.b = np.zeros(k)
        self.losses = []

        for _ in range(self.epoch):
            y_hat = self.predict(X)
            delta_y = y_hat - y

            gradient = delta_y.T @ X
            self.w = self.w - (self.lr / N) * gradient.T
            self.b = self.b - self.lr * delta_y.mean(axis=0)

            loss = self.loss_fn(y, y_hat)
            self.losses.append(loss)

        return self

    def softmax(self, z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=1, keepdims=True)
        exp_z = np.exp(z)
        denominator = exp_z.sum(axis=1, keepdims=True)
        return exp_z / denominator

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.w + self.b
        return self.softmax(z)
