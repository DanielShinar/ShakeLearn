import numpy as np


class LinearRegression:
    def __init__(self, learning_rate=1e-3, n_iters=1000, momentum=0.0):
        # init parameters
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.change = None

    def _get_prediction(self, X):
        return np.dot(X, self.weights)
    
    def _init_params(self):
        self.weights = np.zeros(self.n_features)
    
    def _update_params(self, dw):
        self.weights -= self.lr * dw
    
    def _get_gradients(self, X, y, y_pred):
        # get distance between y_pred and y_true
        error = y_pred - y
        # compute the gradients of weight & bias
        dw = (1 / self.n_samples) * np.dot(X.T, error)
        return dw
    
    def fit(self, X, y):
        # get number of samples & features
        self.n_samples, self.n_features = X.shape
        # init weights & bias
        self._init_params()

        # perform gradient descent for n iterations
        for _ in range(self.n_iters):
            y_pred = self._get_prediction(X)
            dw = self._get_gradients(X, y, y_pred)
            self._update_params(dw)
    
    def predict(self, X):
        y_pred = self._get_prediction(X)
        return y_pred