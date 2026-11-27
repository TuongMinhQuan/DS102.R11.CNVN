
import numpy as np
import cv2 as cv
import os
from tqdm import tqdm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

from svm_soft_margin import SVM, normalize_images

base_data_dir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "chest_xray"
)

label = {
    "NORMAL": -1,
    "PNEUMONIA": 1
}

def format_data(split: str = "train"):
    image_paths = []
    y = []

    for subfolder in label:
        folder = os.path.join(base_data_dir, split, subfolder)

        for image_filename in sorted(os.listdir(folder)):
            if image_filename.lower().endswith((".jpeg", ".jpg", ".png")):
                image_paths.append(os.path.join(folder, image_filename))
                y.append(label[subfolder])

    if not image_paths:
        raise ValueError(f"No images found in {split}")

    X = np.empty((len(image_paths), 512 * 512), dtype = np.uint8)

    for ith, image_path in enumerate(tqdm(image_paths, desc = f"{split} - Reading images")):
        image = cv.imread(image_path, cv.IMREAD_GRAYSCALE)

        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        image = cv.resize(image, (512, 512), interpolation = cv.INTER_NEAREST)
        X[ith] = image.reshape(-1,)

    y = np.array(y)
    return X, y

if __name__ == "__main__":
    X_train, y_train = format_data(split = "train")
    X_test, y_test = format_data(split = "test")

    C = 1
    epochs = 5
    lr = 0.00001
    batch_size = 16

    model = SVM(C = C, epochs = epochs, lr = lr)
    model.fit(X_train, y_train)
    metrics_3 = model.evaluate(X_test, y_test)

    print("\nAssignment 3 - NumPy SVM")
    for metric in metrics_3:
        print(f"{metric}: {metrics_3[metric]:.6f}")

    model_sklearn = SGDClassifier(
        loss = "hinge",
        penalty = "l2",
        alpha = 1 / C,
        learning_rate = "constant",
        eta0 = C * lr,
        fit_intercept = True,
        shuffle = False,
        random_state = 42,
        tol = None
    )

    rng = np.random.default_rng(42)

    for epoch in range(epochs):
        indices = rng.permutation(len(y_train))

        for start in tqdm(range(0, len(indices), batch_size), desc = f"Sklearn epoch {epoch + 1}"):
            batch = indices[start:start + batch_size]
            x_batch = normalize_images(X_train[batch])

            model_sklearn.partial_fit(x_batch, y_train[batch], classes = np.array([-1, 1]))

    predicted_labels = []

    for start in range(0, len(y_test), batch_size):
        x_batch = normalize_images(X_test[start:start + batch_size])
        predicted_labels.extend(model_sklearn.predict(x_batch))

    predicted_labels = np.array(predicted_labels)

    metrics_4 = {
        "precision": precision_score(y_test, predicted_labels, zero_division = 0),
        "recall": recall_score(y_test, predicted_labels, zero_division = 0),
        "f1": f1_score(y_test, predicted_labels, zero_division = 0)
    }

    print("\nAssignment 4 - Scikit-learn SVM")
    for metric in metrics_4:
        print(f"{metric}: {metrics_4[metric]:.6f}")

    print("\nComparison:")
    print(f"{'metric':<12}{'NumPy':>12}{'Sklearn':>12}{'Difference':>14}")

    for metric in metrics_3:
        difference = metrics_4[metric] - metrics_3[metric]

        print(f"{metric:<12}{metrics_3[metric]:>12.6f}"
              f"{metrics_4[metric]:>12.6f}{difference:>14.6f}")