from Supervised.Classification.LogisticRegression import LogisticRegression
import numpy as np

from sklearn.linear_model import LogisticRegression as lg
from sklearn.model_selection import train_test_split as tts 
from sklearn.datasets import load_iris


def accuracy(y_true, y_pred):
    accuracy = np.sum(y_true==y_pred) / len(y_true)
    return accuracy

my_iris = load_iris()
X = my_iris["data"][:,:2]
y = np.array([1 if x==0 else 0 for x in my_iris["target"]])

X_train, X_test, y_train, y_test = tts(X, y, test_size=0.2, random_state=1)

mine = LogisticRegression(n_iters=100)
skler = lg(max_iter=100)

mine.fit(X_train, y_train)
skler.fit(X_train, y_train)

pred_y = mine.predict(X_test)
pred_yy = skler.predict(X_test)

print(f"my model's accuracy: {accuracy(y_test, pred_y)}")
print(f"sklearn model's accuracy: {accuracy(y_test, pred_yy)}")
