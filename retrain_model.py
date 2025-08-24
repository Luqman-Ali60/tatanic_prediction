import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Load Titanic dataset
df = pd.read_csv("titanic.csv")

# Basic cleaning
df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})
df['Age'] = df['Age'].fillna(df['Age'].mean())
df.drop(columns=['Embarked', 'Cabin', 'Fare', 'Ticket', 'Name'], inplace=True)

# Define X and y
X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch']]
y = df['Survived']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model with joblib
joblib.dump(model, 'titanic_rf_model.pkl')
print("✅ Model saved as titanic_rf_model.pkl")
