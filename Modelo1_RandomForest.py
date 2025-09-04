# -- coding: utf-8 --
"""
Created on Sun Oct 13 22:49:18 2024

@author: brayan
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

dataset = pd.read_csv("efecto_corona_datos_final.csv")
X = dataset.iloc[:,:5].values
y = dataset.iloc[:,3].values
X = np.delete(X, 3, 1)
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
labelencoder_X = LabelEncoder()
onehotencoder = OneHotEncoder()
label = labelencoder_X.fit_transform(X[:,[3]])
columna_3_codificada = onehotencoder.fit_transform(label.reshape(-1, 1)).toarray()
columna_3_codificada = np.delete(columna_3_codificada, 0, 1)
X = np.delete(X, 3, 1)
X = np.hstack((X, columna_3_codificada))

feature_names = list(dataset.columns[:3]) + ['Categoria_' + str(i) for i in range(columna_3_codificada.shape[1])]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

from sklearn.preprocessing import StandardScaler
sc_X = StandardScaler()
X_train = sc_X.fit_transform(X_train)
X_test = sc_X.transform(X_test)

from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0)
classifier.fit(X_train, y_train)

y_pred = classifier.predict(X_test)

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred) 

importances = classifier.feature_importances_

plt.figure(figsize=(10, 6))
plt.barh(feature_names, importances)
plt.title("Importancia de las variables para la predicción del efecto corona")
plt.xlabel("Importancia")
plt.ylabel("Variables")
plt.show()