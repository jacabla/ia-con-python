# ==========================================
# CLASE 1 - Librerías Esenciales y Lab
# ==========================================

# --- SECCIÓN 3: NUMPY ---
# Carga la librería. El as np es un apodo para no escribir numpy. cada vez, solo np.
import numpy as np

'''np.mean() — Calcula el promedio automáticamente, sin hacer el cálculo a mano
np.std() — Calcula qué tan dispersos están los números entre sí
vector * 2 — Multiplica todos los elementos a la vez. En Python normal tendrías que hacer un loop '''

# Creamos un vector (lista de números)
#Convierte una lista normal de Python en un array de NumPy, que es mucho más poderoso para matemáticas
vector = np.array([10, 20, 30, 40, 50]) 

print("Vector:", vector)
print("Media:", np.mean(vector)) #calcula la media automaticamente con np.mean() en lugar de hacer el cálculo a mano
print("Desviación estándar:", np.std(vector)) #Mide qué tan separados están los números del promedio. Un número pequeño → todos los números están pegados entre sí. Un número grande → los números están muy dispersos
print("Vector * 2:", vector * 2) #Multiplicó cada número por 2 de una sola vez

''' Resultados
Vector: [10 20 30 40 50]
Media: 30.0
Desviación estándar: 14.142135623730951
Vector * 2: [ 20  40  60  80 100]
'''

# --- SECCIÓN 3: PANDAS ---

import pandas as pd

# Creamos una tabla de datos (como Excel) - uso de .describe() para obtener un resumen estadístico de la tabla
df = pd.DataFrame({
    "horas_estudio": [2, 3, 4, 5, 6],
    "nota": [65, 70, 75, 85, 90]
})

print(df)
print("\nResumen estadístico:")
print(df.describe())

''' Resultados   horas_estudio  nota
0              2    65.   #El número de la izquierda (0,1,2,3,4) es el índice, como el número de fila. Pandas lo agrega automáticamente.
1              3    70
2              4    75
3              5    85
4              6    90

Resumen estadístico:
       horas_estudio       nota
count       5.000000   5.000000
mean        4.000000  77.000000
std         1.581139  10.368221
min         2.000000  65.000000
25%         3.000000  70.000000
50%         4.000000  75.000000
75%         5.000000  85.000000
max         6.000000  90.000000

Explicacion de la tabla de resumen estadístico:

Fila  ahoras_estudio. nota.      ¿Qué significa?
count  5               5         Hay 5 filas de datos
mean  4.0             77.0.      El promedio
std   1.581139        10.368221  La desviación estándar
min   2.0             65.0.      El valor más pequeño
25%   3.0             70.0.      El 25% de datos está por debajo de este valor
50%   4.0             75.0.      El 50% de datos está por debajo de este valor
75%   5.0             85.0.      El 75% de datos está por debajo de este valor
max   6.0             90.0.      El valor más grande
'''


# --- SECCIÓN 3: MATPLOTLIB ---

import matplotlib.pyplot as plt #Carga la librería de gráficos, plt es el apodo para no escribir matplotlib.pyplot cada vez, solo plt.

plt.figure(figsize=(8, 4)) # Define el tamaño del gráfico, ancho 8 y alto 4
plt.plot(df["horas_estudio"], df["nota"], marker="o") #Dibuja la línea. El marker="o" pone un circulito en cada punto
plt.title("Horas de estudio vs nota") # El título del gráfico
plt.xlabel("Horas de estudio") #Los nombres de los ejes
plt.ylabel("Nota") #Los nombres de los ejes
plt.grid(True) #Activa la cuadrícula de fondo
plt.show() # Muestra el gráfico en pantalla 

'''Resultado
Un gráfico de línea con puntos que muestra la relación entre horas de estudio y nota. A medida que las horas de estudio aumentan, 
la nota también aumenta, lo que sugiere una correlación positiva entre estas dos variables.


¿Qué nos dice esta gráfica?
Es muy clara visualmente:

Eje X (horizontal) → Horas de estudio (2 a 6)
Eje Y (vertical) → La nota (65 a 90)
La línea sube → Más horas de estudio = mejor nota 

Esto se llama una correlación positiva, cuando una variable sube, la otra también sube.
'''

# --- SECCIÓN 4: ALGORITMOS DE IA - REGRESIÓN LINEAL ---

from sklearn.linear_model import LinearRegression

X = df[["horas_estudio"]]   # Variable de entrada, Las entradas del modelo, lo que conocemos. Los corchetes dobles [[]] le dicen a Pandas que es una tabla, no una lista simple.
y = df["nota"]              # Variable objetivo - La salida que queremos predecir. Lo que no conocemos.

modelo = LinearRegression()  # Crea el modelo. Básicamente dibuja la línea más cercana a todos los puntos de la gráfica que viste antes
modelo.fit(X, y) # Entrena el modelo. Aquí es donde la máquina aprende la relación entre horas y notas.

prediccion = modelo.predict([[8]]) #Le pregunta al modelo: "Si alguien estudia 7 horas, ¿qué nota sacaría?
print("Predicción para 7 horas de estudio:", prediccion[0])

'''
¿Tiene sentido ese número?
Mira los datos que tenías:
Hora       Nota
2          65
3          70
4          75
5          85
6          90
796.5 ← predijo el modelo
'''

# --- SECCIÓN 5: LABORATORIO ---