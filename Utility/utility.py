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

def train_test_split(X, y, test_size=0.3, random_state=None):
    assert len(X) == len(y)
    
    n_split = int(len(X)*test_size)
    np.random.seed(random_state)
    p = np.random.permutation(len(X))
    
    p_test = p[:n_split]
    p_train = p[n_split:]
    
    X_train, y_train = X[p_train], y[p_train]
    X_test, y_test = X[p_test], y[p_test]
    
    return X_train, X_test, y_train, y_test