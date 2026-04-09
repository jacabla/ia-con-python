# ==========================================
# SECCIÓN 5: LABORATORIO
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# --- PARTE A: CARGA Y EXPLORACIÓN DE DATOS ---

laboratorio_df = pd.DataFrame({
    "horas_estudio": [1, 2, 3, 4, 5, 6, 7, 8],   #Es un DataFrame nuevo, ahora con 3 columnas en vez de 2. Horas, asistencia y nota final.
    "asistencia":    [60, 65, 70, 75, 80, 90, 95, 100], 
    "nota_final":    [55, 60, 65, 72, 78, 85, 90, 96]
})

print("Dimensiones:", laboratorio_df.shape) #Te dice cuántas filas y columnas tiene la tabla. Como preguntar "¿qué tan grande es esto?"
print("\nTipos de datos:")
print(laboratorio_df.dtypes) #Te dice qué tipo de dato es cada columna. Números enteros, decimales, texto, etc.
print("\nResumen estadístico:")
print(laboratorio_df.describe()) #el resumen estadístico te da información sobre cada columna numérica: cuántos datos hay, el promedio, la desviación estándar, el valor mínimo, el valor máximo y 
# los percentiles (25%, 50%, 75%).

'''
Dimensiones: (8, 3)
Significa 8 filas y 3 columnas. Como una tabla de Excel de 8 filas por 3 columnas. Simple. 

Tipos de datos: int64
Las 3 columnas son números enteros (sin decimales). El 64 es solo el tamaño en memoria, no te preocupes por eso ahora. ✅

📊 Resumen estadístico:
      horas_estudio.  asistencia.   nota_final
count  8               8               8
mean   4.0             78.12           73.87
std    2.44            14.14           14.14
min    1.0             60.00           55.0
25%    2.75            68.75           63.7
50%    4.5             77.50           75.0
75%    6.25            87.50           85.0
max    8.0             100.00          96.00

La desviación de nota_final es 14.68 → hay bastante diferencia entre estudiantes 
La desviación de asistencia es 14.5 → también varía bastante
El estudiante mínimo estudia 1 hora, asiste 60% y saca 55 
El estudiante máximo estudia 8 horas, asiste 100% y saca 96
'''


# --- PARTE B: VISUALIZACIÓN ---

plt.figure(figsize=(8, 4))
plt.scatter(laboratorio_df["horas_estudio"], laboratorio_df["nota_final"])
plt.title("Horas de estudio vs nota final")
plt.xlabel("Horas de estudio")
plt.ylabel("Nota final")
plt.grid(True)
plt.show()


'''
Por qué cada cosa? 🤔
plt.scatter() — Nota que ahora usamos scatter en vez de plot. La diferencia es:
Función        Qué dibuja          Cuándo usarla
plt.plot().    Línea conectada.    Cuando los datos tienen un orden (tiempo)
plt.scatter(.) Puntos sueltos.     Cuando quieres ver la relación entre dos variables
En este caso usamos scatter porque queremos ver si los puntos forman un patrón, sin asumir que están conectados.

Lo que confirma la gráfica:
Los puntos forman casi una línea recta hacia arriba ✅
No hay puntos raros o fuera de lugar ✅
Los datos son confiables para entrenar un modelo ✅
'''


# --- PARTE C: ENTRENAMIENTO DEL MODELO ---

X = laboratorio_df[["horas_estudio", "asistencia"]] #Ahora tiene dos columnas de entrada, horas_estudio Y asistencia. El modelo aprende de ambas.
y = laboratorio_df["nota_final"]

X_train, X_test, y_train, y_test = train_test_split(    #— Divide los datos en dos grupos: Train (75%) → para que el modelo aprenda - Test (25%) → para evaluar si aprendió bien
    X, y, test_size=0.25, random_state=42  #El 25% de los datos se reservan para la prueba #Es una semilla para que la división sea siempre igual. El 42 es por convención, puede ser cualquier número 
)

modelo_lab = LinearRegression()
modelo_lab.fit(X_train, y_train)

predicciones = modelo_lab.predict(X_test)

print("Predicciones:", predicciones) #Te muestra las predicciones del modelo para el grupo de prueba. Deberían ser números cercanos a las notas reales de ese grupo.
print("Valores reales:", list(y_test)) #Te muestra las notas reales del grupo de prueba. Deberían ser números cercanos a las predicciones del modelo.
print("MAE:", mean_absolute_error(y_test, predicciones)) #MAE (Error Absoluto Medio) te dice en promedio cuánto se equivocó el modelo. Un número más bajo es mejor. En este caso, el modelo se equivocó en promedio por 3.5 puntos, lo cual es bastante bueno para este tipo de datos.
print("R2:", r2_score(y_test, predicciones)) #R2 (Coeficiente de Determinación) te dice qué porcentaje de la variación en las notas finales se explica por las horas de estudio y la asistencia. Un R2 de 0.95 significa que el modelo explica el 95% de la variación, lo cual es excelente.


'''
Predicciones: [60.27027027 84.32432432]
Valores reales: [60, 85]
MAE: 0.47297297297297547
R2: 0.9983053323593865

Predicciones vs Valores reales:
Valor RealPredicciónDiferencia
Estudiante 1  60.  60.27.   0.27 puntos 
Estudiante 2. 85.  84.32.   0.68 puntos 

Casi perfecto! El modelo se equivocó por menos de 1 punto

MAE: 0.47
El error promedio es de 0.47 puntos. En una escala de notas del 0 al 100 eso es prácticamente nada

MAE cercano a 0 = modelo muy preciso 
MAE muy alto    = modelo impreciso


R2: 0.998
Es casi 1.0, que es la perfección. Significa que el modelo explica el 99.8% de los datos. 
Regla fácil:
R2 = 1.0  → Perfecto 
R2 = 0.8  → Muy bueno 
R2 = 0.5  → Regular 
R2 = 0.0  → El modelo no sirve 
'''


# --- PARTE D: PROBAR CON NUEVOS DATOS ---

nuevo_estudiante = pd.DataFrame({ #Creamos un estudiante nuevo que el modelo nunca ha visto antes. Tiene 6 horas de estudio y 85% de asistencia.
    "horas_estudio": [6],
    "asistencia": [85]
})

pred_nueva = modelo_lab.predict(nuevo_estudiante) #Le preguntamos al modelo "¿Qué nota sacaría este estudiante?"
print("Predicción de nota final:", round(pred_nueva[0], 2)) #Redondea el resultado a 2 decimales para que se vea limpio.

'''
Predicción de nota final: 83.41

🔍 ¿Tiene sentido 83.41?
El estudiante nuevo tiene:

6 horas de estudio
85% de asistencia

Mira los datos originales más cercanos:
Horas   Asistencia.  Nota real
5.      80%.         78
6.      85%.         83.41 ← predicho
7.      95%.         90
¡Perfecto! 83.41 está exactamente entre 78 y 90, tiene toda la lógica. 

Lo que acaba de pasar:
El modelo tomó dos variables (horas + asistencia) y las combinó para dar una predicción más precisa que si solo usara una.

 Lo que completaste hasta ahora:

Parte A → Explorar datos
Parte B → Visualizar datos
Parte C → Entrenar modelo
Parte D → Predecir datos nuevos
'''


#Parte E — Ejercicios para el estudiante
'''
Responde o desarrolla lo siguiente:

¿Qué relación observas entre las horas de estudio y la nota final?
R: a mayor hora de estudio mayor es la probabilidad de obtener una mejor nota final.

¿Qué pasa si aumentas la asistencia y mantienes iguales las horas de estudio?
R; a mayor asistencia mayor es la probabilidad de obtener una mejor nota final.

Cambia los datos del laboratorio y vuelve a entrenar el modelo.

Agrega una nueva columna llamada tareas_entregadas y construye otro modelo.

'''

laboratorio_df["tareas_entregadas"] = [3, 4, 5, 6, 7, 8, 9, 10]

X = laboratorio_df[["horas_estudio", "asistencia", "tareas_entregadas"]]
y = laboratorio_df["nota_final"]
print(laboratorio_df)


'''   horas_estudio  asistencia  nota_final  tareas_entregadas
0              1          60          55                  3
1              2          65          60                  4
2              3          70          65                  5
3              4          75          72                  6
4              5          80          78                  7
5              6          90          85                  8
6              7          95          90                  9
7              8         100          96                 10'''


'''Explica con tus palabras la diferencia entre:
datos de entrada -> Los datos que el modelo usa para aprender. En nuestro caso: horas, asistencia, tareas.
variable objetivo -> Los datos que el modelo usa para aprender. En nuestro caso: horas, asistencia, tareas.
entrenamiento ->  El proceso donde el modelo aprende la relación entre X y y
predicción -> Una vez entrenado, el modelo puede estimar resultados para datos nuevos que nunca vio
Reto adicional
Construye una regla en Python que clasifique estudiantes así:

Excelente: nota >= 90
Bueno: nota entre 75 y 89
En riesgo: nota < 75'''

# --- RETO FINAL ---

def clasificar_estudiante(nota):
    if nota >= 90:
        return "Excelente"
    elif nota >= 75:
        return "Bueno"
    else:
        return "En riesgo"

laboratorio_df["clasificacion"] = laboratorio_df["nota_final"].apply(clasificar_estudiante)
print(laboratorio_df)

