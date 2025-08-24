import pandas as pd
import numpy as np
titanic = pd.read_csv("titanic.csv")
titanic.head()
titanic.info()

titanic['Age'] = titanic['Age'].fillna(titanic['Age'].mean())

titanic['Sex'] = titanic['Sex'].map({'male':0, 'female':1})

titanic = titanic.drop(columns=['Embarked','Cabin','Fare','Ticket','Name','Pclass'])

titanic.info()

x = titanic[['Sex','Age','SibSp','Parch']]
y = titanic['Survived']

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.30, random_state=42)


from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
model.fit(x_train,y_train)
predict=model.predict(x_test)
from sklearn.metrics import accuracy_score
print("Accuracy",accuracy_score(y_test,predict))

all_predictions = model.predict(x)
total_survivors = sum(all_predictions)
print("Predicted number of survivors:", total_survivors)

import joblib

# After training the model
joblib.dump(model, 'titanic_rf_model.pkl')