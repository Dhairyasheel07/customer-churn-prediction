import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("churn.csv")
original_df = df.copy()
#print the 1st 5 rows
print(df.head())

#see the dataset shape
print(df.shape)

#see column names
print(df.columns)

# Check Data Types
print(df.info())

#check for null values
print(df.isnull().sum())

# Remove Missing Rows
df=df.dropna()

# Remove Unnecessary Column bcz has no predictive value.
customer_ids = df["customerID"].copy()
df=df.drop("customerID",axis=1)

# Check Target Variable
print(df["Churn"].value_counts())
print(df.head())

sns.countplot(x="Churn",data=df)
plt.title("Customer Churn Distribution")
plt.show()

''' Typical real insight:
 Month-to-month customers churn more
 1-year / 2-year contracts churn less'''

sns.countplot(x="Contract", hue="Churn", data=df)
plt.title("Churn by Contract Type")
plt.show()


sns.countplot(x="InternetService", hue="Churn", data=df)
plt.title("Churn by Internet Service")
plt.show()

# sns.histplot(data=df, x="tenure", hue="Churn", bins=30)
# plt.title("Tenure Distribution by Churn")
# plt.show()

sns.boxplot(x="Churn", y="tenure", data=df)
plt.title("Tenure vs Churn")
plt.show()



#============================
#Macine learning starts here
#============================

 #Originally your column looks like:(Yes/No)
df["Churn"] = df["Churn"].map({"Yes":1, "No":0})   #What this line does: "Yes" → 1 , "No" → 0

print(df["Churn"].head())

#===========================================================================================
'''The TotalCharges column was stored as an object type due to invalid or missing values. 
I converted it into a numeric format using pd.to_numeric() with errors="coerce",
which replaced invalid entries with NaN. Then I handled missing values by removing those rows.'''
#====================================================================================================


df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df = df.dropna()

df = pd.get_dummies(df,drop_first=True)     #Convert Text to Numbers
print(df.head())

'''✔ Logic
X → all customer data
y → churn (what we predict)'''

X = df.drop("Churn",axis=1)
y = df["Churn"]

print(X.shape)
print(y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)  #fit + tarnsform
X_test = scaler.transform(X_test)   #only transform

print(X_train.shape)
print(X_test)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train,y_train)

# make prediction
y_pred = model.predict(X_test)


probabilities = model.predict_proba(X_test)

prediction_df = original_df.loc[y_test.index].copy()
prediction_df["Predicted_Churn"] = [
    "Yes" if x == 1 else "No"
    for x in y_pred
]
prediction_df["Churn_Probability"] = (
    probabilities[:,1] * 100
).round(2)

prediction_df = prediction_df.sort_values(
    by="Churn_Probability",
    ascending=False
)


from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

prediction_df = prediction_df.sort_values(
    by="Churn_Probability",
    ascending=False
)

prediction_df.to_excel(
    "customer_churn_report.xlsx",
    index=False
)

print("Customer churn report created!")


results = pd.DataFrame({
    "CustomerID": customer_ids.loc[y_test.index],
    "Actual": y_test,
    "Predicted": y_pred,
    "Churn_Probability": probabilities[:,1]
})

results["Churn_Probability"] = (
    results["Churn_Probability"] * 100
).round(2)

results["Prediction_Label"] = results["Predicted"].map({
    1: "Will Leave",
    0: "Will Stay"
})

results = results.sort_values(
    by="Churn_Probability",
    ascending=False
)

results.to_excel(
    "churn_predictions.xlsx",
    index=True
)

print("Excel file created successfully!")

churn_customers = results[results["Predicted"] == 1]

print(churn_customers.head(20))

high_risk = results.sort_values(
    by="Churn_Probability",
    ascending=False
)

print(high_risk.head(20))
print(y_pred[:10])
 
from sklearn.metrics import accuracy_score  #for accuracy

accuracy = accuracy_score(y_test,y_pred)
print("Accuracy:",accuracy)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
print(cm)

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

#Random Forest ML model
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy:", rf_accuracy)

# '''Instead of:

#         Which customers leave?

# You can now answer:

#         Why customers leave?'''

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.head(10))

feature_importance.to_excel(
    "feature_importance.xlsx",
    index=False
)

print("Feature Importance Excel created successfully!")