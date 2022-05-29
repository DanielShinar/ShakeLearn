import numpy as np


class LogisticRegression:
    
    def __init__(self, learning_rate=1e-4, n_iters=1000, momentum=0.0):
        self.lr = learning_rate
        self.momentum = momentum
        self.n_iters = n_iters
        self.weights = None
        self.change = None
        
    def _normalize(self, X):
        m, n = X.shape
        for i in range(n):
            X = (X - X.mean(axis=0))/X.std(axis=0)
        return X
        
    def _get_loglikelihood(self, y, pred_y):
        # used for loss
        m = len(y)
        return -((y.T.dot(np.log(pred_y)))+((1-y).T.dot(np.log(1-pred_y))))/m
    
    def _get_prediction(self, X):
        linear = np.dot(X, self.weights)
        sigmoid = 1 / (1 + np.exp(-linear))
        return sigmoid
    
    def _init_params(self):
        self.weights = np.zeros(self.n_features)
        self.change = 0.0
    
    def _update_params(self, dw):
        self.change = self.lr * dw + self.momentum * self.change
        self.weights -= self.change
    
    def _get_gradients(self, X, y, pred_y):
        error = pred_y - y
        dw = (1 / self.n_samples) * np.dot(X.T, error)
        return dw
    
    def fit(self, X, y, loss=False, loss_freq=10):
        show_loss = self.n_iters / loss_freq
        
        X = self._normalize(X)
        X = np.c_[X, np.ones_like(y)]
        self.n_samples, self.n_features = X.shape
        self._init_params()
        
        for epoch in range(self.n_iters):
            pred_y = self._get_prediction(X)
            dw = self._get_gradients(X, y, pred_y)
            self._update_params(dw)
            if loss and epoch%show_loss == 0:
                print(f"Epoch: {epoch}, Loss: {self._get_loglikelihood(y, pred_y)}")
            
    def predict(self, X):
        X_samples =  X.shape[0]
        X = self._normalize(X)
        X = np.c_[X, np.ones(X_samples)]
        
        pred_y = self._get_prediction(X)
        y_class = [1 if p >= 0.5 else 0 for p in pred_y]
        return np.array(y_class)