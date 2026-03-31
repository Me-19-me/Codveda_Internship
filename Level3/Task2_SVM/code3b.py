from sklearn import svm
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

data = load_iris()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(X, y)

model = svm.SVC(kernel='linear')
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))