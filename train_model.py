import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import joblib


iris = pd.read_csv('iris.csv')


iris = iris.drop(columns=['Id']) 


X = iris.iloc[:, :-1] 
y = iris.iloc[:, -1]  


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)


joblib.dump(knn, 'iris_model.pkl')
joblib.dump(scaler, 'scaler.pkl')  

print("Model and Scaler trained and saved as 'iris_model.pkl' and 'scaler.pkl'.")


accuracy = knn.score(X_test, y_test)
print(f'Model Accuracy: {accuracy * 100:.2f}%')
