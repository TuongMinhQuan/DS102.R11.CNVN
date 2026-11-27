
import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score

def normalize_images(images: np.ndarray):
    if images.dtype == np.uint8:
        return images.astype(np.float32) / 255
    return images

class SVM:
    def __init__(self, C: float = 0.1, epochs: int = 100, lr: float = 0.01):
        self.w = None
        self.bias = None
        self.C = C
        self.epochs = epochs
        self.lr = lr

    def fit(self, X: np.ndarray, y: np.ndarray):
        n, dim = X.shape
        self.w = np.zeros((dim,), dtype = np.float32)
        self.bias = 0
        rng = np.random.default_rng(42)

        for epoch in range(self.epochs):
            pbar = tqdm(rng.permutation(n), desc = f"Epoch {epoch + 1}")
            for step, ith in enumerate(pbar):
                x = normalize_images(X[ith])
                a = int(y[ith])
                y_predict = self.predict(np.expand_dims(x, axis = 0))[0]

                if a * y_predict >= 1:
                    dw = self.w
                    db = 0
                else:
                    dw = self.w + self.C * (-a * x)
                    db = self.C * (-a)

                if step % 100 == 0 or step == n - 1:
                    loss = self.loss_fn(y_predict, a)
                    pbar.set_postfix({"loss": float(loss)})

                self.w = self.w - dw * self.lr
                self.bias = self.bias - db * self.lr

    def loss_fn(self, y_hat: np.ndarray, y: np.ndarray):
        return 0.5 * (self.w.T @ self.w) + self.C * np.where(1 - y * y_hat < 0, 0, 1 - y * y_hat).sum()

    def predict(self, X: np.ndarray):
        if X.dtype != np.uint8:
            return X @ self.w + self.bias

        y_predict = np.empty(X.shape[0], dtype = np.float32)
        for start in range(0, X.shape[0], 16):
            x = normalize_images(X[start:start + 16])
            y_predict[start:start + 16] = x @ self.w + self.bias

        return y_predict

    def evaluate(self, X: np.ndarray, y: np.ndarray):
        y_hat = self.predict(X)
        y_hat = np.where(y_hat > 0, 1, -1)

        precision = precision_score(y, y_hat, zero_division = 0)
        recall = recall_score(y, y_hat, zero_division = 0)
        f1 = f1_score(y, y_hat, zero_division = 0)

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }