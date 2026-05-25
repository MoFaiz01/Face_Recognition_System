import numpy as np

class SVM:

    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_samples, n_features = X.shape

        self.w = np.zeros((len(self.classes_), n_features))
        self.b = np.zeros(len(self.classes_))

        for class_idx, current_class in enumerate(self.classes_):
            y_binary = np.where(y == current_class, 1, -1)
            w = np.zeros(n_features)
            b = 0.0

            for _ in range(self.n_iters):
                for idx, x_i in enumerate(X):
                    condition = y_binary[idx] * (np.dot(x_i, w) - b) >= 1

                    if condition:
                        w -= self.lr * (2 * self.lambda_param * w)
                    else:
                        w -= self.lr * (
                            2 * self.lambda_param * w - np.dot(x_i, y_binary[idx])
                        )
                        b -= self.lr * y_binary[idx]

            self.w[class_idx] = w
            self.b[class_idx] = b

    def predict(self, X):
        scores = np.dot(X, self.w.T) - self.b
        best_class_indices = np.argmax(scores, axis=1)
        return self.classes_[best_class_indices]
