# Q1. Create a file “people.txt” with the following data:
# "AGE", "AGEGROUP", "HEIGHT", "STATUS", "YEARSMARRIED"
# 21, "adult", 6.0, "single", -1
# 2, "child", 3, "married", 0
# 18, "adult", 5.7, "married", 20
# 221, "elderly", 5, "widowed", 2
# 34, "child", -7, "married", 3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# (i)Read the data from the file “people.txt”.

df = pd.read_table("people.txt", delimiter=",")

print(df)

print(df.describe())

print(df.describe())

# (ii)Create a ruleset E that contain rules to check for the following conditions:
# 1. The age should be in the range 0-150.
# 2. The age should be greater than years married.
# 3. The status should be married or single or widowed.
# 4. If age is less than 18 the age group should be child, if age is between 18 and 65 the age group should be adult, if age is more than 65 the age group should be elderly.

def ruleset(df):
    df['Rule1']= df['AGE'].apply(lambda x:True if x>0 and x<150 else False)
    df['Rule2']= df.apply(lambda x:True if x.AGE > x.YEARSMARRIED else False, axis=1)
    df['Rule3']= df['STATUS'].apply(lambda x:True if x == 'married' or x== 'single' or x=='widowed' else False)
    df['Rule4']= df.apply(lambda x:True if ((x.AGE < 18 and x.AGEGROUP == 'child') or
                                        (x.AGE >= 18 and x.AGE <= 65 and x.AGEGROUP == 'adult') or
                                        (x.AGE > 65 and x.AGEGROUP == 'elderly'))
                                         else False, axis=1)

ruleset(df)

print(df)

# iii) Check whether ruleset E is violated by the data in the file people.txt.

ruleset(df)
print(df)

# iv) Summarize the results obtained in part (iii).

df_rule_followed = df.iloc[:,5:]
print(df_rule_followed)

df_rule_followed = df_rule_followed.astype(int)
print(df_rule_followed)

print(df_rule_followed.describe())

# v) Visualize the results obtained in part (iii)

plt.figure()
df_rule_followed.apply(lambda x: len(x) -  x.sum()).plot(kind='bar')
plt.xlabel('Rules')
plt.ylabel('no. of rules violated')
plt.show()
