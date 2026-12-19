import numpy as np
from kmeans import KMeans

X_1 = np.random.multivariate_normal((2, 2), ((1, 0), (0, 1)), size = 1200)
X_2 = np.random.multivariate_normal((8, 3), ((1, 0), (0, 1)), size = 200)
X_3 = np.random.multivariate_normal((3, 6), ((1, 0), (0, 1)), size = 1000)

X = np.concatenate([X_1, X_2, X_3], axis = 0)

model = KMeans(K = 3)
model.fit(X)

print(model.centroids)