import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report
import joblib

ruta_dataset = "dataset_gestos"

X = []
y = []

for gesto in os.listdir(ruta_dataset):
    carpeta = os.path.join(ruta_dataset, gesto)
    if not os.path.isdir(carpeta):
        continue

    for archivo in os.listdir(carpeta):
        if archivo.endswith(".npy"):
            datos = np.load(os.path.join(carpeta, archivo))
            X.append(datos)
            y.append(gesto)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modelo = SVC(kernel='linear')
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
print(classification_report(y_test, y_pred))

joblib.dump(modelo, "modelo_gestos.pkl")
print("Modelo guardado como modelo_gestos.pkl")