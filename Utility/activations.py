import numpy as np


def leaky_relu(x, eps=0.01):
    x = x.astype('float')
    x[x<0] *= eps
    return x

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)