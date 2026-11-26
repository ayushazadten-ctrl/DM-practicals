import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn import metrics

iris = load_iris()

df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
df_iris['Class'] = iris.target

df_iris.head(2)

df_iris.shape

df_iris.info()

df_iris.describe()

scaler = StandardScaler() 
scaled_X = scaler.fit_transform(df_iris.iloc[:, :-1])

df_iris_scaled = pd.DataFrame(scaled_X, columns = list(df_iris.columns)[:-1])

df_iris_scaled["class"] = df_iris["Class"]

df_iris_scaled.head()

df_iris_scaled.describe()

import matplotlib.pyplot as plt

plt.scatter(df_iris_scaled["petal length (cm)"], df_iris_scaled["petal width (cm)"])

X= df_iris_scaled.iloc[:, :-1]
Y= df_iris_scaled["class"]

X

Y

from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters = 3, random_state = 1 , n_init = 'auto')

kmeans.fit(X)

center = kmeans.cluster_centers_

identified_clusters = kmeans.fit_predict(X)
identified_clusters

temp1= X[identified_clusters == 0]
temp2= X[identified_clusters == 1]
temp3= X[identified_clusters == 2]

#Plotting the results
plt.scatter(temp1.iloc[:, 2], temp1.iloc[:,3], color = 'red')
plt.scatter(temp2.iloc[:, 2], temp2.iloc[:,3], color = 'black')
plt.scatter(temp3.iloc[:, 2], temp3.iloc[:,3], color = 'blue')
plt.show()

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

neigh= NearestNeighbors(n_neighbors=2)

nbrs=neigh.fit(X)

distances, indices = nbrs.kneighbors(X)

distances = np.sort(distances, axis=0)
distances= distances[:, 1]
plt.plot(distances)
plt.grid()
plt.show()

dbscan=DBSCAN(eps=0.6,min_samples=3)
dbscan.fit(X)

identified_clusters_db= dbscan.fit_predict(X)
identified_clusters_db

unique_clusters = np.unique(identified_clusters_db)

li = []
for i in range(len(unique_clusters)):
    li.append(X[identified_clusters_db == unique_clusters[i]])

import random
no_of_colors = len(li)
color= ["#"+''.join([random.choice('0123456789ABCDEF') for i in range(6)]) for j in range(no_of_colors)] 

#Plotting the results
for i in range(len(li)):
    plt.scatter(li[i].iloc[:,2], li[i].iloc[:, 3], color = color[i])
plt.show()

from sklearn.cluster import AgglomerativeClustering

hier_clus = AgglomerativeClustering(n_clusters =3)
hier_clus.fit(X)

identified_clusters_hc = hier_clus.fit_predict(X)
identified_clusters_hc

temp1= X[identified_clusters_hc ==0]
temp2= X[identified_clusters_hc ==1]
temp3= X[identified_clusters_hc ==2]

#Plotting the results

plt.scatter(temp1.iloc[:, 2], temp1.iloc[:,3], color = 'red')
plt.scatter(temp2.iloc[:, 2], temp2.iloc[:,3], color = 'black')
plt.scatter(temp3.iloc[:, 2], temp3.iloc[:,3], color = 'blue')
plt.show()


from scipy.cluster import hierarchy

clusters = hierarchy.linkage(X, method="ward")
plt.figure(figsize=(25,16))
dendrogram= hierarchy.dendrogram(clusters)
