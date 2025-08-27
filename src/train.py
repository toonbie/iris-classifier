import os
import argparse
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay , precision_recall_fscore_support , accuracy_score
from joblib import dump

parser = argparse.ArgumentParser(description='Train a model with specified test size and random state.')
parser.add_argument('--test-size', type=float, default=0.3, help='Proportion of the dataset to include in the test split.')
parser.add_argument('--random-state', type=int, default=42, help='Random seed for reproducibility.')
args = parser.parse_args()
iris = load_iris()
X = iris.data      # shape (150, 4)
y = iris.target    # shape (150,)
print(iris.feature_names, iris.target_names)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.random_state)
from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Predictions:", y_pred[:5])
print("True labels:", y_test[:5])
accuracy = accuracy_score(y_test, y_pred)
print("Tree precision_recall_fscore_supportc: \n",precision_recall_fscore_support(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
print("Tree Accuracy: \n", accuracy)

if not os.path.exists('outputs'):
    os.makedirs('outputs', exist_ok=True)
    print("'outputs' directory created successfully.")
else:
    print("'outputs' directory already exists'")
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.savefig('outputs/confusion_matrix.png')
plt.close()

dump(model, 'outputs/my_model.joblib')

from sklearn.svm import SVC
model2 = SVC()
model2.fit(X_train, y_train)
y_pred2 = model2.predict(X_test)
print("SVC accuracy:", accuracy_score(y_test, y_pred2))
from sklearn.neighbors import KNeighborsClassifier
model3 = KNeighborsClassifier(n_neighbors=5)
model3.fit(X_train, y_train)
y_pred3 = model3.predict(X_test)
print("k-NN accuracy:", accuracy_score(y_test, y_pred3))

# All models were 100% accurate on this small dataset and it was hard to figure out the difference
