import numpy as np
from numpy.random import rand

bounds = np.asarray([[-1.0, 1.0]])


def mse_loss(predicted_y, true_y):
    return np.sum((predicted_y-true_y)**2).mean()


def mse_loss_grad(predicted_y, true_y):
    return 2*(predicted_y-true_y).mean()


class LinearRegressionGD:
    def __init__(self, x_, y_, lr=0.01, momentum=0.0, objective=mse_loss, derivative=mse_loss_grad):
        self.X = x_
        self.Y = y_
        self.lr = lr
        self.momentum = momentum
        self.objective = objective
        self.derivative = derivative
        self.theta = None

    def predict(self, x_):
        return x_@self.theta

    def train(self, epochs=1000, show=False, show_step=10):
        self.theta = np.random.randn(self.X.shape[1])
        print(self.theta)
        change = np.zeros_like(self.theta)

        for epoch in range(epochs):
            predicted_y = self.predict(self.X)
            grad = self.derivative(predicted_y, self.Y)
            new_change = (self.momentum * change) - (self.lr * grad)
            self.theta += new_change
            change = new_change
            if epoch % show_step == 0 and show:
                loss = self.objective(predicted_y, self.Y)
                print(f'epoch: {epoch}, loss: {loss}, new theta: {self.theta}')
        return self.theta
