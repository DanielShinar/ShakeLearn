import numpy as np
from Utility.utility import standardize


class knn:
    def __init__(self, n_neighbors=5 ,distance_norm=2):
        self.k = n_neighbors
        self.l_norm = distance_norm
    
    def _get_distance(self, a, b):
        return (np.sum(np.abs(a-b)**self.l_norm, axis=1))**(1/self.l_norm)
    
    def _predict_one(self, x_row):
        distances = self._get_distance(self.X, x_row)
        k_ind = distances.argsort()[:self.k]
        nn = self.y[k_ind]
        verdict = np.bincount(nn)
        return np.argmax(verdict)
    
    def fit(self, X_, y_):
        self.X = standardize(X_)
        self.y = y_
    
    def predict(self, X):
        if len(X.shape) == 1:
            return self._predict_one(X)    
        else:
            predicted_y = [self._predict_one(x_row) for x_row in X]
            return np.array(predicted_y)