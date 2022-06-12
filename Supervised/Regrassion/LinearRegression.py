import numpy as np
from Utility.utility import add_bias
from Utility.utility import standardize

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
        self.change = self.lr * dw + self.momentum * self.change
        self.weights -= self.change
    
    def _get_gradients(self, X, y, y_pred):
        error = y_pred - y
        dw = (1 / self.n_samples) * np.dot(X.T, error)
        return dw
    
    def fit(self, X, y):
        X = standardize(X)
        X = add_bias(X)
        
        self.n_samples, self.n_features = X.shape
        self._init_params()

        for _ in range(self.n_iters):
            y_pred = self._get_prediction(X)
            dw = self._get_gradients(X, y, y_pred)
            self._update_params(dw)
    
    def predict(self, X):
        X = add_bias(X)
        
        y_pred = self._get_prediction(X)
        return y_pred