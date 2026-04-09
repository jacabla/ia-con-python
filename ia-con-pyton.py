# Ejemplo simple: una "regla inteligente" básica
edad = 18
ingreso = 450000

if edad >= 18 and ingreso >= 300000:
    decision = "Aprobado"
else:
    decision = "Revisar solicitud"

print("Resultado:", decision)


# Variables y tipos de datos
nombre = "Ana"
edad = 22
promedio = 91.5
activo = True

print(type(nombre))
print(type(edad))
print(type(promedio))
print(type(activo))

# Condicionales
nota = 78

if nota >= 90:
    print("Excelente")
elif nota >= 70:
    print("Aprobado")
else:
    print("Debe reforzar")


# Ciclos
numeros = [2, 4, 6, 8, 10]
suma = 0

for n in numeros:
    suma += n

promedio = suma / len(numeros)
print("Promedio:", promedio)



# Funciones
def calcular_promedio(lista):
    return sum(lista) / len(lista)

datos = [10, 20, 30, 40]
print("Promedio:", calcular_promedio(datos))


# Listas y diccionarios
estudiantes = [
    {"nombre": "Luis", "nota": 88},
    {"nombre": "María", "nota": 95},
    {"nombre": "Carlos", "nota": 72}
]

for estudiante in estudiantes:
    print(estudiante["nombre"], "->", estudiante["nota"])