import numpy as np
from Utility.utility import add_bias
from Utility.utility import standardize

class SVM:
    def __init__(self, learning_rate=1e-3, lambda_param=1e-2, n_iters=1000, momentum=0.0):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.momentum = momentum
        self.change = None

    def _init_weights(self, X):
        n_features = X.shape[1]
        self.w = np.zeros(n_features)

    def _get_cls_map(self, y):
        return np.where(y <= 0, -1, 1)

    def _satisfy_constraint(self, x, idx):
        linear_model = np.dot(x, self.w)
        return self.cls_map[idx] * linear_model >= 1
    
    def _get_gradients(self, constrain, x, idx):
        if constrain:
            dw = self.lambda_param * self.w
            return dw
        
        dw = self.lambda_param * self.w - np.dot(self.cls_map[idx], x)
        return dw
    
    def _update_weights(self, dw):
        self.change = self.lr * dw + self.momentum * self.change
        self.w -= self.change
    
    def fit(self, X, y):
        X = standardize(X)
        X = add_bias(X)
        
        self._init_weights(X)
        self.cls_map = self._get_cls_map(y)
        
        for it in range(self.n_iters):
            for idx, x in enumerate(X):
                constrain = self._satisfy_constraint(x, idx)
                dw = self._get_gradients(constrain, x, idx)
                self._update_weights(dw)
        
    def predict(self, X):
        estimate = np.dot(X, self.w)
        prediction = np.sign(estimate)
        return np.where(prediction == -1, 0, 1)