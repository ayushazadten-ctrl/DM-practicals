# import the necessary libraries:
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from IPython.display import HTML, display

#Load the Iris dataset:
iris = load_iris()
iris

X = iris.data
X

y = iris.target
y

#Create a pandas DataFrame from the data:
df = pd.DataFrame(X, columns=iris.feature_names)
df['target'] = y
#to print the dataset
display(df)


display(iris)

df.loc[np.random.choice(df.index,20), 'sepal length (cm)'] = np.nan


# Introduce outliers
df.loc[np.random.choice(df.index, 5), 'petal width (cm)'] = 100

# Introduce some incorrect labels
df.loc[np.random.choice(df.index, 5), 'target'] = 99

# Display the first few rows to verify
print(df.head(10))

print(df.to_string()) #print dataframe in the form of string

HTML(df.to_html())# another way to print

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check for outliers in numerical columns
print("\nDataset description (check for outliers):")
print(df.describe())


# Check for unexpected values in the target column
print("\nUnique values in target column:")
print(df['target'].value_counts())

df.shape # displays the no. of rows and coloumns

df.info()

df.describe()

df.head(12)

df.isna().sum()

df1= df.dropna(thresh=5)

df1.info()

display(df1)

num1=df1.shape
num1

num=df.shape
num

num1=list(num1)
num1

num=list(num)
num

print("number of observations that are complete : ", num1[0])

print("Percentage of observations that are complete : ", (num1[0]/num[0])*100)

df.iloc[:,:4] = df.iloc[:,:4].replace(np.inf, np.nan)

df

#df.iloc[:,:4] = df.iloc[:,:4].fillna(0)  # replaces NaN with 0

#df.iloc[:,:4] = df.iloc[:,:4].replace(specific_value, np.nan) # replaces specific value with NaN

#print(df.iloc[:,:4].isna().sum()) # check for NaN values

# df = df.dropna() # drop rows with NaN values

df

#first replace target class with text
df['target'] = df['target'].replace({0: 'Iris-setosa', 1: 'Iris-versicolor', 2: 'Iris-virginica'})

display (df)

print(df.to_string())

rule1 = df['target'].apply(lambda x: True if x== 'Iris-setosa' or x== 'Iris-versicolor' or x=='Iris-virginica' else False)
rule2 = df.iloc[:,:4].apply(lambda x: True if all(y>0 for y in x) else False, axis=1)
rule3 = df.apply(lambda x:True if x['petal length (cm)'] >=2*x['petal width (cm)'] else False, axis=1)
rule4 = df['sepal length (cm)'].apply(lambda x: True if x<=30 else False)
rule5 = df.apply(lambda x:True if x['sepal length (cm)'] > x['petal length (cm)'] else False, axis=1)

rule1

rule3

df['petal width (cm)'] = df['petal width (cm)'].replace(0.2, 1.2)

display (df)

rule3

rule4

rule5

df_rules=pd.DataFrame({"Rule1":rule1, "Rule2":rule2, "Rule3":rule3, "Rule4":rule4, "Rule5":rule5})
df_rules= df_rules.astype(int)
df_rules

df_rules["Rule1"].value_counts()

df_rules["Rule2"].value_counts()

df_rules["Rule3"].value_counts()

df_rules["Rule4"].value_counts()

df_rules["Rule5"].value_counts()

plt.figure()
df_rules.apply(lambda x:len(x) -x.sum()).plot(kind='bar')
plt.xlabel("Rules")
plt.ylabel("Number of records that violate the Rules")

df["sepal length (cm)"].plot(kind="box")

df

df["petal width (cm)"].plot(kind="box")

df["sepal width (cm)"].plot(kind="box")

quantile = df["sepal length (cm)"].quantile([0.0, 0.25, 0.50, 0.75, 1])
quantile

quantile = df["petal width (cm)"].quantile([0.0, 0.25, 0.75, 1])
quantile

df["sepal length (cm)"].describe()
