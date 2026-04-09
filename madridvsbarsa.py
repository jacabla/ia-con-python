#Predecir cuántos goles mete el Real Madrid y el Barcelona basándose en datos históricos de sus últimos partidos.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# --- Variables iniciales ---
LOCAL = 1
VISITANTE = 0


# --- Pandas, creacion del dataframe ---
df_madrid = pd.DataFrame({
    "ocasiones_creadas": [9, 7, 11, 6, 8, 7, 10, 8, 12, 6, 9, 11, 7, 13, 8, 10, 6, 8, 5, 10],
    "tiros_totales":     [7, 5, 8,  4, 6, 5, 8,  6, 9,  4, 7, 8, 5, 10, 6, 8,  4, 6, 3,  7],
    "tiros_a_puerta":    [4, 3, 5,  2, 4, 3, 5,  4, 6,  2,4, 5, 3,  7, 4, 5,  2, 4, 1,  5],
    "local_visitante":   [LOCAL, VISITANTE, LOCAL, VISITANTE, LOCAL,
                          LOCAL, VISITANTE, LOCAL, LOCAL, VISITANTE,
                          LOCAL, LOCAL, VISITANTE, LOCAL, VISITANTE,
                          LOCAL, VISITANTE, LOCAL, VISITANTE, LOCAL],
    "goles_partido_ant": [None,2, 1, 3, 0, 2, 1, 3, 2, 4, 1, 2, 3, 1, 4, 2, 3, 1, 2, 0],
    "goles_anotados":    [2, 1, 3, 0, 2, 1, 3, 2, 4, 1, 2, 3, 1, 4, 2, 3, 1, 2, 0, 3]
})
df_madrid.fillna(df_madrid.mean(), inplace=True)

print("Dimensiones:", df_madrid.shape) 
print("\nTipos de datos:")
print(df_madrid.dtypes) 
print(df_madrid.describe()) 

df_barsa = pd.DataFrame({
    "ocasiones_creadas": [8, 6, 10, 5, 7, 6, 9, 7, 11, 5,
                          8, 10, 6, 12, 7, 9, 5, 7, 4, 9],
    "tiros_totales":     [6, 4, 7, 3, 5, 4, 7, 5, 8, 3,
                          6, 7, 4, 9, 5, 7, 3, 5, 2, 6],
    "tiros_a_puerta":    [3, 2, 4, 1, 3, 2, 4, 3, 5, 1,
                          3, 4, 2, 6, 3, 4, 1, 3, 1, 4],
    "local_visitante":   [VISITANTE, LOCAL, VISITANTE, LOCAL, VISITANTE,
                          VISITANTE, LOCAL, VISITANTE, VISITANTE, LOCAL,
                          VISITANTE, VISITANTE, LOCAL, VISITANTE, LOCAL,
                          VISITANTE, LOCAL, VISITANTE, LOCAL, VISITANTE],
    "goles_partido_ant": [None,1, 2, 4, 1, 3, 2, 4, 1, 3, 2, 1, 3, 2, 5, 1, 2, 3, 1, 2],
    "goles_anotados":    [1, 2, 4, 1, 3, 2, 4, 1, 3, 2, 1, 3, 2, 5, 1, 2, 3, 1, 2,0]
})
df_barsa.fillna(df_barsa.mean(), inplace=True)

print("Dimensiones:", df_barsa.shape) 
print("\nTipos de datos:")
print(df_barsa.dtypes) 
print(df_barsa.describe()) 

# --- Graficos - Matplotlib ---
#Graficas separadas
plt.figure(figsize=(20, 6))
plt.scatter(df_madrid["tiros_a_puerta"], df_madrid["goles_anotados"])
plt.title("Real Madrid - Tiros a puerta vs goles anotados")
plt.xlabel("Tiros a puerta")
plt.ylabel("Goles anotados")
plt.grid(True)
plt.show()


plt.figure(figsize=(20, 6))
plt.scatter(df_barsa["tiros_a_puerta"], df_barsa["goles_anotados"])
plt.title("Barcelona - Tiros a puerta vs goles anotados")
plt.xlabel("Tiros a puerta")
plt.ylabel("Goles anotados")
plt.grid(True)
plt.show()


# Graficas juntas
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Madrid
ax1.scatter(df_madrid["tiros_a_puerta"], df_madrid["goles_anotados"], color="white", edgecolors="purple")
ax1.set_title("Real Madrid")
ax1.set_xlabel("Tiros a puerta")
ax1.set_ylabel("Goles anotados")
ax1.grid(True)

# Barcelona
ax2.scatter(df_barsa["tiros_a_puerta"], df_barsa["goles_anotados"], color="blue", edgecolors="red")
ax2.set_title("Barcelona")
ax2.set_xlabel("Tiros a puerta")
ax2.set_ylabel("Goles anotados")
ax2.grid(True)

plt.suptitle("Tiros a puerta vs Goles anotados")
plt.show()

# --- Entrenamiento del modelo - Scikit-learn ---
#Entrenamiento del modelo para Madrid
X = df_madrid[["ocasiones_creadas", "tiros_totales", "tiros_a_puerta", "local_visitante", "goles_partido_ant"]] #Ahora tiene 5 columnas de entrada.
y = df_madrid["goles_anotados"]

X_train, X_test, y_train, y_test = train_test_split(    #— Divide los datos en dos grupos: Train (75%) → para que el modelo aprenda - Test (25%) → para evaluar si aprendió bien
    X, y, test_size=0.25, random_state=42  #El 25% de los datos se reservan para la prueba #Es una semilla para que la división sea siempre igual. El 42 es por convención, puede ser cualquier número 
)

modelo_lab_madrid = LinearRegression()
modelo_lab_madrid.fit(X_train, y_train)

predicciones = modelo_lab_madrid.predict(X_test)

print("Predicciones Madrid:", predicciones) #Te muestra las predicciones del modelo para el grupo de prueba. Deberían ser números cercanos a las notas reales de ese grupo.
print("Valores reales:", list(y_test)) #Te muestra las notas reales del grupo de prueba. Deberían ser números cercanos a las predicciones del modelo.
print("MAE:", mean_absolute_error(y_test, predicciones)) #MAE (Error Absoluto Medio) te dice en promedio cuánto se equivocó el modelo. Un número más bajo es mejor. En este caso, el modelo se equivocó en promedio por 3.5 puntos, lo cual es bastante bueno para este tipo de datos.
print("R2:", r2_score(y_test, predicciones))


#Entrenamiento del modelo para Barcelona
X = df_barsa[["ocasiones_creadas", "tiros_totales", "tiros_a_puerta", "local_visitante", "goles_partido_ant"]] #Ahora tiene 5 columnas de entrada.
y = df_barsa["goles_anotados"]

X_train, X_test, y_train, y_test = train_test_split(    #— Divide los datos en dos grupos: Train (75%) → para que el modelo aprenda - Test (25%) → para evaluar si aprendió bien
    X, y, test_size=0.25, random_state=42  #El 25% de los datos se reservan para la prueba #Es una semilla para que la división sea siempre igual. El 42 es por convención, puede ser cualquier número 
)

modelo_lab_barsa = LinearRegression()
modelo_lab_barsa.fit(X_train, y_train)

predicciones = modelo_lab_barsa.predict(X_test)

print("Predicciones Barsa:", predicciones) #Te muestra las predicciones del modelo para el grupo de prueba. Deberían ser números cercanos a las notas reales de ese grupo.
print("Valores reales:", list(y_test)) #Te muestra las notas reales del grupo de prueba. Deberían ser números cercanos a las predicciones del modelo.
print("MAE:", mean_absolute_error(y_test, predicciones)) #MAE (Error Absoluto Medio) te dice en promedio cuánto se equivocó el modelo. Un número más bajo es mejor. En este caso, el modelo se equivocó en promedio por 3.5 puntos, lo cual es bastante bueno para este tipo de datos.
print("R2:", r2_score(y_test, predicciones))

# Saca el promedio de los últimos 20 partidos
promedio_madrid = df_madrid.mean()
print(promedio_madrid)

# Usa esos promedios como entrada al modelo
proximo_madrid = pd.DataFrame({
    "ocasiones_creadas":  [promedio_madrid["ocasiones_creadas"]],
    "tiros_totales":      [promedio_madrid["tiros_totales"]],
    "tiros_a_puerta":    [promedio_madrid["tiros_a_puerta"]],
    "local_visitante":   [LOCAL],
    "goles_partido_ant": [promedio_madrid["goles_anotados"]]
})

goles_madrid = modelo_lab_madrid.predict(proximo_madrid)
print("Goles esperados Madrid:", round(goles_madrid[0], 2))

promedio_barsa = df_barsa.mean()

proximo_barsa = pd.DataFrame({
    "ocasiones_creadas":  [promedio_barsa["ocasiones_creadas"]],
    "tiros_totales":      [promedio_barsa["tiros_totales"]],
    "tiros_a_puerta":    [promedio_barsa["tiros_a_puerta"]],
    "local_visitante":   [VISITANTE],
    "goles_partido_ant": [promedio_barsa["goles_anotados"]]
})

goles_barsa = modelo_lab_barsa.predict(proximo_barsa)
print("Goles esperados Barça:", round(goles_barsa[0], 2))