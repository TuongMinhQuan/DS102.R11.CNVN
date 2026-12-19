import numpy as np
import matplotlib.pyplot as plt

class K2means:
    def __init__(self, K: int) -> None:
        self.K = K
        self.centroids = []

    def init_centroids(self, X: np.ndarray):
        N = X.shape[0]
        return X[np.random.choice(N, self.K, replace = False)].copy()

    def assign_labels(self, X: np.ndarray):
        D = np.sum((X[:, None] - self.centroids) ** 2, axis = 2)
        return np.argmin(D, axis = 1)

    def update_centroids(self, X: np.ndarray, labels: np.ndarray):
        centroids = self.centroids.copy()

        for k in range(self.K):
            if np.any(labels == k):
                centroids[k] = np.mean(X[labels == k], axis = 0)

        return centroids

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype = float)
        self.centroids = self.init_centroids(X)

        for i in range(100):
            labels = self.assign_labels(X)
            centroids = self.update_centroids(X, labels)

            if np.allclose(self.centroids, centroids):
                self.centroids = centroids
                break

            self.centroids = centroids

        return self.assign_labels(X)

def generate_data(n1, n2, n3, Sigma2):
    rng = np.random.default_rng(42)
    Sigma1 = np.eye(2)
    X1 = rng.multivariate_normal([2, 2], Sigma1, n1)
    X2 = rng.multivariate_normal([8, 3], Sigma1, n2)
    X3 = rng.multivariate_normal([3, 6], Sigma2, n3)

    return np.vstack((X1, X2, X3))

def plot_clusters(X, labels, centroids, title):
    plt.scatter(X[:, 0], X[:, 1], c = labels, s = 10)
    if centroids is not None:
        plt.scatter(centroids[:, 0], centroids[:, 1], c = "red", marker = "X", s = 100)
    plt.title(title)
    plt.axis("equal")

def run_kmeans(X, sizes, seeds, title):
    print(title)
    plt.figure(figsize = (4 * (len(seeds) + 1), 4))
    plt.subplot(1, len(seeds) + 1, 1)
    plot_clusters(X, np.repeat([0, 1, 2], sizes), None, "Original data")

    for i, seed in enumerate(seeds):
        np.random.seed(seed)
        model = K2means(3)
        labels = model.fit(X)
        sse = np.sum((X - model.centroids[labels]) ** 2)
        print("Seed:", seed, "- SSE:", round(sse, 2))
        plt.subplot(1, len(seeds) + 1, i + 2)
        plot_clusters(X, labels, model.centroids, "Seed " + str(seed))

    plt.tight_layout()

if __name__ == "__main__":
    # K-Means - Assignment 1
    X = generate_data(200, 200, 200, np.eye(2))
    run_kmeans(X, [200, 200, 200], [0, 95], "K-Means - Assignment 1")

    # K-Means - Assignment 2
    X = generate_data(1200, 200, 1000, np.eye(2))
    run_kmeans(X, [1200, 200, 1000], [0, 183], "K-Means - Assignment 2")

    # K-Means - Assignment 3
    X = generate_data(200, 200, 200, np.array([[10, 0], [0, 1]]))
    run_kmeans(X, [200, 200, 200], [1], "K-Means - Assignment 3")

    plt.show()