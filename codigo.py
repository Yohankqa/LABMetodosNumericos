import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# =====================================================
# 1. DATASET (TERRENOS - SUCRE)
# =====================================================
df = pd.DataFrame({
    "Precio": [68000, 52000, 38000, 75000, 45000, 32000, 80000, 55000, 36000, 72000],
    "m2":     [120, 100, 90, 140, 110, 85, 150, 105, 95, 130],

    # Variables dummy (codificación categórica)
    "Centro":   [1,0,0,1,0,0,1,0,0,1],
    "Mercado":  [0,1,0,0,1,0,0,1,0,0],
    "Alejado":  [0,0,1,0,0,1,0,0,1,0],

    "Plano":    [1,1,0,1,1,0,1,1,0,1],
    "Papeles":  [1,1,1,1,0,1,1,1,0,1]
})

# =====================================================
# 2. MODELO MATEMÁTICO
# =====================================================
# Forma teórica:
# Precio = β0 + β1(m2) + β2(Centro) + β3(Mercado)
#        + β4(Alejado) + β5(Plano) + β6(Papeles) + ε

X = df.drop("Precio", axis=1)
y = df["Precio"]

modelo = LinearRegression()
modelo.fit(X, y)

# =====================================================
# 3. PARÁMETROS DEL MODELO (ECUACIÓN APRENDIDA)
# =====================================================
b0 = modelo.intercept_
coef = modelo.coef_

print("ECUACIÓN DEL MODELO APRENDIDO:\n")

print("Precio =")
print(f"{b0:.2f}", end=" ")

for i, col in enumerate(X.columns):
    print(f"+ ({coef[i]:.2f} * {col})", end=" ")

print("\n")

# =====================================================
# 4. FUNCIÓN DE PREDICCIÓN MANUAL (MATEMÁTICA)
# =====================================================
def predecir(m2, centro, mercado, alejado, plano, papeles):
    # y = β0 + Σ βi xi
    x = np.array([m2, centro, mercado, alejado, plano, papeles])
    return b0 + np.sum(coef * x)

# =====================================================
# 5. EJEMPLO (TERRENO NUEVO)
# =====================================================
# 140 m², zona centro, plano, papeles al día
precio_estimado = predecir(140, 1, 0, 0, 1, 1)

print("PREDICCIÓN DEL MODELO:")
print(round(precio_estimado, 2), "USD")