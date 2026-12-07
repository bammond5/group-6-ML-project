import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


data = pd.read_csv("../../data/processed_data_updated.csv")

print(f"Data shape after feature engineering: {data.shape}")

X = data.drop(['TARGET'],axis=1).values
y = data['TARGET'].values
X_train,X_test,y_train,y_test = train_test_split(X, y, random_state=42, test_size=0.3,stratify=y) 

logit = LogisticRegression(max_iter=1000)

model_accuracy = cross_val_score(logit, X_train, y_train, cv=10, scoring="accuracy") # increased cv to 10 for better accuracy estimation

print(f"Logit Accuracy: {pd.Series(model_accuracy).describe()}")