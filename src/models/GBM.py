import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import GradientBoostingClassifier

data = pd.read_csv("../../data/processed_data_updated.csv")

print(f"Data dimensions: {data.shape}")

X = data.drop(['TARGET'],axis=1).values
y = data['TARGET'].values
X_train,X_test,y_train,y_test = train_test_split(X, y, random_state=42, test_size=0.3,stratify=y) 

gbm_clf = GradientBoostingClassifier(random_state=42) # added hyperparameters to improve model performance
model_accuracy =cross_val_score(gbm_clf, X_train, y_train, cv=10, scoring="accuracy") # increased cv to 10 for better accuracy estimation

print(f"Random Forest Accuracy: {pd.Series(model_accuracy).describe()}")
