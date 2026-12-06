import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

data = pd.read_csv("../../data/processed_data_updated.csv")

print(f"Data dimensions: {data.shape}")

X = data.drop(['TARGET'],axis=1).values
y = data['TARGET'].values
X_train,X_test,y_train,y_test = train_test_split(X, y, random_state=42, test_size=0.3,stratify=y) # added stratify=y to ensure that the train and test sets have the same proportion of classes as the original dataset

random_forest_clf = RandomForestClassifier(random_state=42,n_jobs=-1) # added hyperparameters to improve model performance
forest_accuracy =cross_val_score(random_forest_clf, X_train, y_train, cv=10, scoring="accuracy") # increased cv to 10 for better accuracy estimation

print(f"Random Forest Accuracy: {pd.Series(forest_accuracy).describe()}")
