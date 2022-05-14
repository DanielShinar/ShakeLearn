from Supervised.Regrassion.LinearRegression_GD import LinearRegressionGD
import numpy as np

x=np.array([0,1,2],dtype=np.float32)
y=np.array([1,3,7],dtype=np.float32)
X=np.c_[np.ones_like(x),x,x**2]

model = LinearRegressionGD(X, y, momentum=0.9)
theta = model.train(50, show=True)

print('Done!')
print(f'theta is {theta}')
