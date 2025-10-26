import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler  
DataSet = pd.read_csv('DATA.csv')
DataSet = DataSet.fillna(DataSet.mean(numeric_only=True))
for col in DataSet.columns:
    if DataSet[col].dtype == 'object':
        DataSet[col] = DataSet[col].fillna(DataSet[col].mode()[0])
DataSet = pd.get_dummies(DataSet, drop_first=True)
x = DataSet.iloc[:, :-1]
y = DataSet.iloc[:, -1]
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)
x_train, x_test, y_train, y_test = train_test_split(x_scaled, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=500, solver='liblinear')
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy after Scaling:", accuracy)
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
import joblib
joblib.dump(model, 'loan_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
