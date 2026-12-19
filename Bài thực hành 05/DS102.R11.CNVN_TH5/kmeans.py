import numpy as np

class KMeans:
    def __init__(self, K: int) -> None:
        self.K = K
        self.centroids = []

    def init_centroids(self, X: np.ndarray):
        N = X.shape[0]
        return X[np.random.choice(N, self.K, replace = False)]

    def assign_labels(self, X: np.ndarray):
        D = np.sqrt(np.sum((X[:, np.newaxis] - self.centroids) ** 2, axis = 2))
        return np.argmin(D, axis = 1)

    def has_converged(self, new_centroids: np.ndarray, centroids: np.ndarray) -> bool:
        return np.allclose(new_centroids, centroids)

    def update_centroids(self, X: np.ndarray, labels: np.ndarray):
        d = X.shape[1]
        centroids = np.zeros((self.K, d))

        for k in range(self.K):
            Xk = X[labels == k, :]
            if len(Xk) == 0:
                centroids[k, :] = self.centroids[k, :]
            else:
                centroids[k, :] = np.mean(Xk, axis = 0)
        return centroids

    def fit(self, X: np.ndarray) -> None:
        self.centroids = self.init_centroids(X)

        while True:
            labels = self.assign_labels(X)
            new_centroids = self.update_centroids(X, labels)
            if self.has_converged(new_centroids, self.centroids):
                self.centroids = new_centroids
                break
            self.centroids = new_centroids