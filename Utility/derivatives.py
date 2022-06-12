import numpy as np


def leaky_relu_der(x, eps=0.01):
    x[x>0] = 1
    x[x<0] = eps
    return x

def sigmoid_der(output):
    return output * (1 - output)

def tanh_der(output):
    return 1 - output**2