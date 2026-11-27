# pip install efficient_apriori

import numpy as np
import pandas as pd
from efficient_apriori import apriori

df=pd.read_csv("groceriesDataset.csv")

df.shape

print(df)

df["Item(s)"].value_counts()

#The line of code df["Item(s)"].value_counts() is used to count the occurrences of each unique value in the "Item(s)" column of the DataFrame df.
#Let's break it down:
#df["Item(s)"]: This selects the "Item(s)" column from the DataFrame df.
#.value_counts(): This method counts the number of occurrences of each unique value in the selected column.
#The result will be a Series where:
#The index contains the unique values (items) found in the "Item(s)" column.
#The values are the counts of how many times each unique item appears.**

df.isnull().sum() # No. of cells that are blank in respective columns

#Drop all rows that have less than 5 Non-Null values

df.dropna(thresh=5, inplace=True)

print(df)

# Check missing values
print(df.isnull().sum())

# Drop columns having less than 3729 non-null values
df.dropna(thresh=3729, axis=1, inplace=True)

# Check missing values
print(df.isnull().sum())

# Forward fill missing values (maximum 3 consecutive values)
df = df.ffill(limit=3)

print(df)

# Backward fill missing values (maximum 3 consecutive values)
df = df.bfill(limit=3)

# Check missing values again
print(df.isnull().sum())

print(df)


df.drop(["Item(s)"],axis=1, inplace=True) #Remove first column from dataset

df1=df.values.tolist() #Convert the DataFrame df into a list of lists, 
#where each inner list represents a row from the DataFrame, and assign this result to df1."

print(df1)

itemsets,rules = apriori(df1, min_support=0.02, min_confidence=0.05)

itemsets

rules

itemsets,rules = apriori(df1, min_support=0.1, min_confidence=0.2)

itemsets

rules

items= df.stack() # 

df.head(5)

items

import matplotlib.pyplot as plt

plt.figure()
check=items.value_counts()#.head(10).plot(kind="bar")

check

items.value_counts().head(10).plot(kind="bar")
plt.xlabel("Top 10 frequent itemsets")
plt.ylabel("Frequency")
plt.show()

np.random.seed(42)


new_df = pd.DataFrame({
    'Receipt': np.random.randint(1, 1001, size=3537),  # Random integers from 1 to 1000
    'food': np.random.randint(1, 6, size=3537),        # Random integers from 1 to 5
    'quantity': np.random.randint(0, 50, size=3537)    # Random integers from 0 to 49
})


# Adjust 'Receipt' to match the statistics
new_df['Receipt'] = np.floor(new_df['Receipt'] * 0.498145321).astype(int)

# Adjust 'food' to match the statistics
new_df['food'] = np.random.normal(2.986146, 1.403204, size=3537).clip(1, 5).round().astype(int)

# Adjust 'quantity' to match the statistics
new_df['quantity'] = np.random.normal(24.222353, 14.722389, size=3537).clip(0, 49).round().astype(int)

# Verify the shape
print(new_df.shape)

#Display summary statistics
print(new_df.describe())

# Check for null values
print(new_df.isna().sum())

new_df.to_csv('myfile.csv', index=False)

new_df=pd.read_csv("myfile.csv")

new_df.columns =[ "receipt", "food", "quantity"]

new_df.head()

new_df.isna().sum()

new_df.shape

new_df.describe()

new_df["food"] = new_df["food"].map({1:"milk", 2:"sugar", 3:"chocolate", 4:"apples", 5:"curd"}) 

new_df.head(5)

li=[]

for i in new_df["receipt"].unique():
    li.append([])

li = new_df.groupby("receipt")["food"].apply(list).tolist()

itemsets,rules = apriori(li, min_support=0.02, min_confidence=0.05)

itemsets

rules

itemsets,rules = apriori(df1, min_support=0.1, min_confidence=0.2)

itemsets

rules

unique_food= new_df["food"].unique()

unique_food

count = {}
for i in range(new_df.shape[0]):
    if new_df["food"][i] not in count:
        count[new_df["food"][i]] = new_df["quantity"][i]
    else:
        count[new_df["food"][i]] = new_df["quantity"][i] + count[new_df["food"][i]]

count

count = pd.Series(count)
count

plt.figure()
count.plot(kind="bar")
plt.xlabel("Frequent items")
plt.ylabel("Frequency")

new_df.shape[0]

new_df
