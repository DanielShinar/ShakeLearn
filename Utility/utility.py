import numpy as np


def MinMaxNorm(X):
    X_min = np.min(X, axis=0)
    X_max = np.max(X, axis=0)
    X = (X - X_min) / (X_max - X_min)
    return X

def standardize(X):
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X = (X - X_mean) / X_std
    return X

def add_bias(X):
    n_samples = X.shape[0]
    return np.c_[X, np.ones(n_samples)]

def accuracy(y_true, y_pred):
    accuracy = np.sum(y_true==y_pred) / len(y_true)
    return accuracy