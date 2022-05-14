import numpy as np


class LinearRegressionNormal:
    def __init__(self, x_, y_):
        self.X = x_
        self.Y = y_
        self.theta = None

    def train(self):
        t = np.linalg.inv(self.X.T.dot(self.X)).dot(self.X.T).dot(self.Y)
        self.theta = t

    def predict(self, x_):
        return x_.dot(self.theta)
