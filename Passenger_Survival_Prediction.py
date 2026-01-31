import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

data = pd.read_csv("train.csv")
data = data[["Pclass","Sex","Age","Fare","Survived"]]
data["Age"].fillna(data["Age"].median(), inplace = True)
le = LabelEncoder()
data["Sex"] = le.fit_transform(data["Sex"])
X = data.drop("Survived", axis = 1)
Y = data["Survived"]
X_train, X_test , Y_train , Y_test = train_test_split(X,Y,test_size=0.2, random_state= 42)
model = DecisionTreeClassifier(criterion= "entropy", max_depth= 4 , random_state= 42)
model.fit(X_train,Y_train)
y_predict = model.predict(X_test)
print("Accuracy Score: ", accuracy_score(Y_test,y_predict))
print("Confusion Matrix: ", confusion_matrix(Y_test,y_predict))
print("Classification Report: ", classification_report(Y_test,y_predict))

plt.figure(figsize=(12,8))
plot_tree(model , feature_names= X.columns, class_names=["Survived","Not Survived"],filled= True,
          rounded= True , fontsize= 4)
plt.show()