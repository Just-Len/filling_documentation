import numpy as np
import pandas as pd

df = pd.read_csv("diario_combinado_rellenado.csv")

#Dirección continua (0–360°) desde donde viene el viento,
#calculada a partir de las componentes u (este-oeste) y v (norte-sur).
dir_cont = (np.degrees(np.arctan2(df["u"], df["v"])) + 180) % 360

#Donde u = 0 y v = 0 no hay viento (calmo) → la dirección no tiene sentido.
mask_calm = (df["u"] == 0) & (df["v"] == 0)
dir_cont[mask_calm] = np.nan

#defino las direcciones permitidas en la variable (8 direcciones estándar).
rumbos = np.array([0, 45, 90, 135, 180, 225, 270, 315])

#Convierto la serie a un array de NumPy para trabajar vectorizado.
angulos = dir_cont.to_numpy()

#Máscara de ángulos válidos (no NaN).
mask_valid = ~np.isnan(angulos)

#Para cada ángulo válido, se busca el rumbo mas cercano:
#se crea una matriz |ángulo - cada rumbo|
#argmin(axis=1) devuelve el índice del rumbo más cercano
idx_cercano = np.abs(angulos[mask_valid, None] - rumbos[None, :]).argmin(axis=1)

#Se hace array nuevo lleno de NaN y rellenamos solo donde hay datos válidos,
#con la dirección más cercana
angulos_discretos = np.full_like(angulos, np.nan, dtype=float)
angulos_discretos[mask_valid] = rumbos[idx_cercano]

#Se guarda el resultado en la columna final
df["direccion_grados"] = angulos_discretos
df