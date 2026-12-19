import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cbook import get_sample_data
from KMeans_Clustering import K2means, generate_data

class GMM:
    def __init__(self, K: int) -> None:
        self.K = K
        self.means = []
        self.covs = []
        self.weights = []
        self.log_likelihood = []

    def init_parameters(self, X: np.ndarray):
        p = X.shape[1]
        model = K2means(self.K)
        model.fit(X)

        self.means = model.centroids.copy()
        self.weights = np.ones(self.K) / self.K
        cov = np.cov(X, rowvar = False) + 1e-6 * np.eye(p)
        self.covs = np.array([cov.copy() for k in range(self.K)])

    def log_gaussian(self, X: np.ndarray, k: int):
        p = X.shape[1]
        diff = X - self.means[k]
        cov = self.covs[k]

        _, log_det = np.linalg.slogdet(cov)
        D = np.sum(diff * np.linalg.solve(cov, diff.T).T, axis = 1)

        return -0.5 * (p * np.log(2 * np.pi) + log_det + D)

    def e_step(self, X: np.ndarray):
        P = np.zeros((len(X), self.K))

        for k in range(self.K):
            P[:, k] = np.log(self.weights[k]) + self.log_gaussian(X, k)

        max_P = np.max(P, axis = 1, keepdims = True)
        P = np.exp(P - max_P)
        total = np.sum(P, axis = 1, keepdims = True)

        return P / total, np.sum(max_P + np.log(total))

    def m_step(self, X: np.ndarray, P: np.ndarray):
        p = X.shape[1]
        Nk = np.sum(P, axis = 0)

        for k in range(self.K):
            if Nk[k] > 1e-10:
                self.means[k] = np.sum(P[:, k, None] * X, axis = 0) / Nk[k]
                diff = X - self.means[k]
                self.covs[k] = (diff.T * P[:, k]) @ diff / Nk[k]
                self.covs[k] += 1e-6 * np.eye(p)

        self.weights = np.maximum(Nk, 1e-10)
        self.weights /= np.sum(self.weights)

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype = float)
        self.init_parameters(X)
        P, ll = self.e_step(X)
        self.log_likelihood = [ll]

        for i in range(100):
            self.m_step(X, P)
            P, ll = self.e_step(X)
            self.log_likelihood.append(ll)

            if abs(self.log_likelihood[-1] - self.log_likelihood[-2]) < 1e-4:
                break

        return np.argmax(P, axis = 1)

    def predict(self, X: np.ndarray):
        P, _ = self.e_step(X)
        return np.argmax(P, axis = 1)

if __name__ == "__main__":
    # GMM - Assignment 1
    X = generate_data(200, 200, 200, np.array([[10, 0], [0, 1]]))

    np.random.seed(42)
    model = GMM(3)
    labels = model.fit(X)

    print("GMM - Assignment 1")
    print("Means:", model.means)
    print("Weights:", model.weights)
    print("Initial log-likelihood:", round(model.log_likelihood[0], 2))
    print("Final log-likelihood:", round(model.log_likelihood[-1], 2))

    # GMM - Assignment 2
    IMAGE_PATH = None

    if IMAGE_PATH is None:
        IMAGE_PATH = get_sample_data("Minduka_Present_Blue_Pack.png", asfileobj = False)

    image = plt.imread(IMAGE_PATH)

    if np.issubdtype(image.dtype, np.integer):
        image = image.astype(float) / np.iinfo(image.dtype).max

    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis = 2)

    if image.shape[2] == 4:
        alpha = image[:, :, 3:]
        image = image[:, :, :3] * alpha + (1 - alpha)

    H, W, C = image.shape
    pixels = image.reshape(-1, 3)

    np.random.seed(42)
    indices = np.random.choice(len(pixels), min(6000, len(pixels)), replace = False)
    np.random.seed(42)
    model = GMM(4)
    model.fit(pixels[indices])
    labels = model.predict(pixels).reshape(H, W)

    border = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    background = np.argmax(np.bincount(border))
    mask = labels != background

    result = np.dstack((image, mask.astype(float)))

    fig, axes = plt.subplots(1, 3, figsize = (9, 3))
    images = [image, mask, np.where(mask[:, :, None], image, 0.8)]
    titles = ["Original image", "Mask", "Background removed"]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap = "gray")
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()

    plt.show()