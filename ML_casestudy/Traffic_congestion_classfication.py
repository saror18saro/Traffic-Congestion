import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import chi2
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Dataset
data = {
'Vehicle':[20,45,30,60,15,50,35,25,70,40,55,22,18,65,48,33,28,75,38,52],
'Width':[10,8,12,7,11,9,10,12,6,8,7,11,10,6,9,12,11,5,8,7],
'Signal':[40,30,35,25,45,28,33,38,20,32,27,41,44,22,29,36,39,18,31,26],
'Time':['Morning','Evening','Afternoon','Evening','Night','Evening',
'Morning','Afternoon','Evening','Morning','Evening','Night',
'Night','Evening','Morning','Afternoon','Morning','Evening','Morning','Evening'],
'Congestion':['Low','High','Medium','High','Low','High','Medium','Medium',
'High','Medium','High','Low','Low','High','Medium','Medium','Medium','High','Medium','High']
}

df = pd.DataFrame(data)

# Encoding
le = LabelEncoder()
df['Time'] = le.fit_transform(df['Time'])
df['Congestion'] = le.fit_transform(df['Congestion'])

X = df.drop('Congestion',axis=1)
y = df['Congestion']

# Chi Square
chi_scores = chi2(X,y)

# Split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

# Model
model = DecisionTreeClassifier()
model.fit(X_train,y_train)

# Prediction
pred = model.predict(X_test)

# Accuracy
print("Accuracy:",accuracy_score(y_test,pred))
