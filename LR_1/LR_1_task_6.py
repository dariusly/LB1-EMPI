import numpy as np
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from utilities import visualize_classifier

data = np.loadtxt('data_multivar_nb.txt', delimiter=',')
X, y = data[:, :-1], data[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)

models = {
    'SVM (RBF)': SVC(kernel='rbf', C=1.0, gamma='scale'),
    'Naive Bayes': GaussianNB(),
}

print(f"{'Модель':<14}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}   | CV(3) acc / F1")
for name, model in models.items():
    model.fit(X_train, y_train)
    p = model.predict(X_test)
    cv_acc = cross_val_score(model, X, y, scoring='accuracy', cv=3).mean()
    cv_f1 = cross_val_score(model, X, y, scoring='f1_weighted', cv=3).mean()
    print(f"{name:<14}{accuracy_score(y_test, p):>10.3f}"
          f"{precision_score(y_test, p, average='weighted'):>11.3f}"
          f"{recall_score(y_test, p, average='weighted'):>9.3f}"
          f"{f1_score(y_test, p, average='weighted'):>9.3f}   | {cv_acc:.3f} / {cv_f1:.3f}")
    print(confusion_matrix(y_test, p))
    visualize_classifier(model, X_test, y_test, name)
