import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.read_csv("data.csv")

X = data[["Hours", "SocialMedia", "Sleep"]]
y = data["Addiction"]

model = DecisionTreeClassifier()
model.fit(X, y)

hours = int(input("Enter phone usage hours: "))
social = int(input("Enter social media hours: "))
sleep = int(input("Enter sleep hours: "))

result = model.predict([[hours, social, sleep]])

print("Addiction Level:", result[0])