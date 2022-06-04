from Utility.utility import accuracy
from Utility.utility import standardize

from sklearn.model_selection import train_test_split as tts 
from sklearn.datasets import load_breast_cancer as load_data

from Supervised.DecisionTree import DecisionTree
from sklearn.tree import DecisionTreeClassifier


my_data = load_data()
X, y = my_data.data, my_data.target
X = standardize(X)

X_train, X_test, y_train, y_test = tts(X, y, test_size=0.2)

mine = DecisionTree(max_depth=10, criterion="gini")
skler = DecisionTreeClassifier(max_depth=10, criterion="gini")

mine.fit(X_train, y_train)
skler.fit(X_train, y_train)

pred_y = mine.predict(X_test)
pred_yy = skler.predict(X_test)

print(f"my model's accuracy: {accuracy(y_test, pred_y)}")
print(f"sklearn model's accuracy: {accuracy(y_test, pred_yy)}")
