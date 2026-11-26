# import the necessary libraries:
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import HTML, display
from sklearn.datasets import load_iris
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

scaler = StandardScaler() 
scaler1 = MinMaxScaler()

iris=load_iris()
df=pd.DataFrame(iris.data, columns=iris.feature_names)
df["Class"] = iris.target

df.head()

len(df.columns)

X=df.iloc[:, :4]

X

print("Mean:\n",X.mean())

print("Standard Deviation:\n",X.std())

scaled_iris_data = scaler.fit_transform(X)

scaled_iris_data = pd.DataFrame(scaled_iris_data, columns=X.columns)

scaled_iris_data.head

#StandardScaler standardizes features by removing the mean and scaling to unit variance.
#It's useful when your features have different units or when you want to make features comparable.

scaled_iris_data1 = scaler1.fit_transform(X)
scaled_iris_data1 = pd.DataFrame(scaled_iris_data1, columns=X.columns)
scaled_iris_data1.head

#MinMaxScaler scales features to a given range (default is [0, 1]).
#It's useful when you need values in a specific range, like for neural networks with sigmoid activation functions.

# USING ANOTHER DATASET "WINE"

wine=load_wine()
df1=pd.DataFrame(wine.data, columns=wine.feature_names)
df1["Class"] = wine.target
df1.head()
len(df1.columns)
Y=df1.iloc[:, :13]
display (Y)
print("Mean:\n",Y.mean())
print("Standard Deviation:\n",Y.std())
scaled_wine_data = scaler.fit_transform(Y)
scaled_wine_data = pd.DataFrame(scaled_wine_data, columns=Y.columns)
scaled_wine_data.head
scaled_wine_data1 = scaler1.fit_transform(Y)
scaled_wine_data1 = pd.DataFrame(scaled_wine_data1, columns=Y.columns)
scaled_wine_data1.head


df1.head()
len(df1.columns)
