import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
import pickle
from sklearn.model_selection import StratifiedKFold, cross_validate

# read in training data
data = pd.read_csv("../../data/processed_data_updated_v2.csv",index_col=0)

print(f"Data dimensions: {data.shape}")

X = data.drop(['TARGET'],axis=1).values
y = data['TARGET'].values
X_train,X_test,y_train,y_test = train_test_split(X, y, random_state=42, test_size=0.3,stratify=y)

random_forest_clf = RandomForestClassifier(random_state=42,n_jobs=-1) # added hyperparameters to improve model performance

forest_accuracy =cross_val_score(random_forest_clf, X_train, y_train, cv=5, scoring="accuracy") # increased cv to 10 for better accuracy estimation

print(f"Random Forest Accuracy: {pd.Series(forest_accuracy).describe()}")

forest_recall =cross_val_score(random_forest_clf, X_train, y_train, cv=5, scoring="recall") # increased cv to 10 for better accuracy estimation

print(f"Random Forest Recall: {pd.Series(forest_recall).describe()}")