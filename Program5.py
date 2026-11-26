# import the necessary libraries:
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

iris=load_iris()
X=iris.data
Y=iris.target

iris_df= pd.DataFrame(X, columns=iris.feature_names)

iris_df

iris_df["class"]=Y

iris_df.info()

iris_df.describe()

iris_df.isnull().sum()

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler() 

scaled_iris=scaler.fit_transform(iris_df.iloc[:, :-1])

X=pd.DataFrame(scaled_iris, columns=iris.feature_names)

X.head(2)

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.25, random_state=1)

X_train.shape

X_test.shape

Y_train.shape

Y_test.shape

from sklearn.tree import DecisionTreeClassifier
from sklearn import tree

dec_tree = DecisionTreeClassifier(criterion = 'entropy')


dec_tree.fit(X_train, Y_train)

prediction = dec_tree.predict(X_test)

prediction

tree.plot_tree(dec_tree)

import matplotlib.pyplot as plt
from sklearn import metrics

fn= iris.feature_names

fn

cn=['setosa', 'versicolor', 'verginica'] # class names

fig, axes = plt.subplots(nrows=1, ncols=1, figsize=(4,4), dpi=300)
tree.plot_tree(dec_tree, feature_names=fn, class_names=cn, filled=True);

from sklearn import metrics
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_estimator(dec_tree, X_test, Y_test)

accuracy_dt=metrics.accuracy_score(Y_test, prediction)*100

print("Accuracy: ", accuracy_dt)

print("Classifiaction Report: \n", metrics.classification_report(Y_test, prediction))

from sklearn.neighbors import KNeighborsClassifier

knn= KNeighborsClassifier()

knn.fit(X_train, Y_train)

prediction2=knn.predict(X_test)

prediction2

ConfusionMatrixDisplay.from_estimator(knn, X_test, Y_test)

accuracy_knn=metrics.accuracy_score(Y_test, prediction2)*100

accuracy_knn

print("Accuracy: ", accuracy_knn)

print("Classifiaction Report: \n", metrics.classification_report(Y_test, prediction2))

from sklearn.naive_bayes import GaussianNB

nb= GaussianNB() 

nb.fit(X_train,Y_train)

prediction_nb=nb.predict(X_test)

ConfusionMatrixDisplay.from_estimator(nb, X_test, Y_test)

accuracy_nb=metrics.accuracy_score(Y_test, prediction_nb)*100

print("Naive Bayes Accuracy: ", accuracy_nb)
print("Classifiaction Report: \n", metrics.classification_report(Y_test, prediction_nb))

acc=[]
dec_tree = DecisionTreeClassifier(criterion= 'entropy')
for i in range(10):
    X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.25,random_state = i+1)

    dec_tree.fit(X_train, Y_train)
    prediction=dec_tree.predict(X_test)
    acc.append(metrics.accuracy_score(Y_test, prediction))

acc = sum(acc) / len(acc)
acc_rs_iris_dt = acc*100
print("Accuracy on the test data", acc_rs_iris_dt, "%")

acc=[]
knn = KNeighborsClassifier()
for i in range(10):
    X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.25,random_state = i+1)
    knn.fit(X_train, Y_train)
    prediction2=knn.predict(X_test)
    acc.append(metrics.accuracy_score(Y_test, prediction2))

acc = sum(acc) / len(acc)
acc_rs_iris_knn = acc*100
print("Accuracy on the test data", acc_rs_iris_knn, "%")

acc=[]
nb = GaussianNB()
for i in range(10):
    X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.25,random_state = i+1)
    nb.fit(X_train, Y_train)
    prediction3=nb.predict(X_test)
    acc.append(metrics.accuracy_score(Y_test, prediction3))

acc = sum(acc) / len(acc)
acc_rs_iris_nb = acc*100
print("Accuracy on the test data", acc_rs_iris_nb, "%")

from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
dec_tree = DecisionTreeClassifier(criterion= 'entropy')
score1= cross_val_score(dec_tree, X, Y, cv=4)
acc_cv_iris_dt=score1.mean()*100
print("Accuracy of the test data", acc_cv_iris_dt, "%")


knn = KNeighborsClassifier()
score2= cross_val_score(knn, X, Y, cv=4)
acc_cv_iris_knn=score2.mean()*100
print("Accuracy of the test data", acc_cv_iris_knn, "%")

nb = GaussianNB()
score3= cross_val_score(nb, X, Y, cv=4)
acc_cv_iris_nb=score3.mean()*100
print("Accuracy of the test data", acc_cv_iris_nb, "%")

print("Accuracy of Decision Tree Model on Iris Data using Holdout Method: ", accuracy_dt)
print("Accuracy of KNN Model on Iris Data using Holdout Method: ", accuracy_knn)
print("Accuracy of Naive Bayes Model on Iris Data using Holdout Method: ", accuracy_nb)

print("Accuracy of Decision Tree Model on Iris Data using Random Subsampling Method: ", acc_rs_iris_dt)
print("Accuracy of KNN Model on Iris Data using Random Subsampling Method: ", acc_rs_iris_knn)
print("Accuracy of Naive Bayes Model on Iris Data using Random Subsampling Method: ", acc_rs_iris_nb)

print("Accuracy of Decision Tree Model on Iris Data using Cross Validation Method: ", acc_cv_iris_dt)
print("Accuracy of KNN Model on Iris Data using Cross Validation Method: ", acc_cv_iris_knn)
print("Accuracy of Naive Bayes Model on Iris Data using Cross Validation Method: ", acc_cv_iris_nb)

import matplotlib.pyplot as plt
X= ['Decision Tree', 'KNN','Naive Bayes']
Y_iris=[accuracy_dt, accuracy_knn, accuracy_nb]
X_axis=np.arange(len(X))
plt.bar(X_axis - 0.2, Y_iris, 0.4, label="Iris")
plt.xlabel("Classifier used")
plt.ylabel("Percentage of Accuracy acheived")
plt.title("Accuracy of Classifiers using Holdout Method")
plt.xticks(X_axis, X, rotation = 20)
plt.legend()
plt.show()

import matplotlib.pyplot as plt
X= ['Decision Tree', 'KNN','Naive Bayes']
Y_iris=[acc_rs_iris_dt, acc_rs_iris_knn, acc_rs_iris_nb]
X_axis=np.arange(len(X))
plt.bar(X_axis - 0.2, Y_iris, 0.4, label="Iris")
plt.xlabel("Classifier used")
plt.ylabel("Percentage of Accuracy acheived")
plt.title("Accuracy of Classifiers using Random Subsampling Method")
plt.xticks(X_axis, X, rotation = 20)
plt.legend()
plt.show()

import matplotlib.pyplot as plt
X= ['Decision Tree', 'KNN','Naive Bayes']
Y_iris=[acc_cv_iris_dt, acc_cv_iris_knn, acc_cv_iris_nb]
X_axis=np.arange(len(X))
plt.bar(X_axis - 0.2, Y_iris, 0.4, label="Iris")
plt.xlabel("Classifier used")
plt.ylabel("Percentage of Accuracy acheived")
plt.title("Accuracy of Classifiers using Cross Validation Method")
plt.xticks(X_axis, X, rotation = 20)
plt.legend()
plt.show()
