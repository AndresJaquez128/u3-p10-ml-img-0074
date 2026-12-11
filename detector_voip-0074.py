# Jaquez Andres NC = 0074 | Fecha 2/12/2026
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

print("==========================================================")
print("Jaquez Andres NC = 0074 | Fecha 2/12/2026")
print("UIII Act 10: Clasificación de Paquetes VoIP (Semisupervisado)")
print("==========================================================\n")

# --------------------------------------------------
# PASO 1: Creación de carpeta y carga del Dataset (Ejercicio No 30)
# --------------------------------------------------
os.makedirs("datos-0074", exist_ok=True)

# Ejercicio No 30: Clasificación de paquetes VoIP (Llamada clara vs Congestión)
datos_voip = {
    "Llamada_ID": [f"CALL-{i:03d}" for i in range(1, 13)],
    "Jitter_ms": [8, 12, 95, 110, 9, 10, 14, 7, 100, 120, 90, 105],
    "Perdida_Paquetes_Pct": [0.2, 0.5, 14.0, 18.0, 0.3, 0.1, 0.4, 0.2, 15.0, 19.0, 12.0, 16.0],
    "Etiqueta": [1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1]  # 1=Audio HD, 0=Cortes/Mala, -1=Sin etiquetar
}

df = pd.DataFrame(datos_voip)

# Guardamos los datos originales en CSV
df.to_csv("datos-0074/paquetes_voip-0074.csv", index=False)

print("--- TABLA DE DATOS ORIGINALES DE PAQUETES VOIP (0074) ---")
print(df)

print("\n--- RESUMEN DE ETIQUETAS INICIALES (0074) ---")
print(df["Etiqueta"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    1: "Audio HD (1)",
    0: "Cortes / Mala (0)"
}))

# --------------------------------------------------
# PASO 2: Escalado de Características
# --------------------------------------------------
X = df[["Jitter_ms", "Perdida_Paquetes_Pct"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# --------------------------------------------------
# PASO 3: Configuración y Entrenamiento Semisupervisado
# --------------------------------------------------
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.80,
    verbose=True
)

print("\n--- INICIANDO AUTO-ENTRENAMIENTO SEMISUPERVISADO (0074) ---")
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las predicciones finales para todas las llamadas
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Calidad_Final"] = df["Prediccion_Final"].map({
    1: "Audio HD (Llamada Clara)",
    0: "Cortes / Congestión"
})

# Guardamos la tabla clasificada
df.to_csv("datos-0074/paquetes_voip_clasificados-0074.csv", index=False)

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO (0074) ---")
print(df["Calidad_Final"].value_counts())

print("\n--- TABLA COMPLETA CON CALIDAD VOIP PROPAGADA (0074) ---")
print(df[["Llamada_ID", "Jitter_ms", "Perdida_Paquetes_Pct", "Etiqueta", "Calidad_Final"]])

# --------------------------------------------------
# PASO 4: Evaluación de Precisión Real
# --------------------------------------------------
# Etiquetas reales esperadas según las métricas de red de los 12 registros:
# Jitter bajo (7-14 ms) y pérdida mínima (0.1-0.5%) -> 1 (Audio HD)
# Jitter alto (90-120 ms) y pérdida elevada (12-19%) -> 0 (Cortes/Mala)
etiquetas_reales = np.array([1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0])
precision = accuracy_score(etiquetas_reales, df["Prediccion_Final"]) * 100

print("\n--- EVALUACIÓN DEL MODELO (0074) ---")
print(f"Precisión alcanzada entrenando solo con 4 llamadas conocidas: {precision:.2f}%")

# --------------------------------------------------
# PASO 5: Visualización Comparativa (Antes vs. Después)
# --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Estado inicial (solo 4 etiquetados y 8 en gris)
sns.scatterplot(
    data=df,
    x="Jitter_ms",
    y="Perdida_Paquetes_Pct",
    hue="Etiqueta",
    palette={-1: "lightgray", 1: "dodgerblue", 0: "crimson"},
    s=130,
    ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (8 Llamadas Sin Etiquetar) - NC 0074")
axes[0].set_xlabel("Jitter (ms)")
axes[0].set_ylabel("Pérdida de Paquetes (%)")
axes[0].grid(True, linestyle="--", alpha=0.5)

# Gráfica 2: Resultado tras el aprendizaje semisupervisado
sns.scatterplot(
    data=df,
    x="Jitter_ms",
    y="Perdida_Paquetes_Pct",
    hue="Calidad_Final",
    palette={"Audio HD (Llamada Clara)": "dodgerblue", "Cortes / Congestión": "crimson"},
    s=130,
    ax=axes[1]
)
axes[1].set_title("2. Clasificación VoIP Semisupervisada - Jaquez Andres 0074")
axes[1].set_xlabel("Jitter (ms)")
axes[1].set_ylabel("Pérdida de Paquetes (%)")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# --------------------------------------------------
# PASO 6: Evaluador de Calidad VoIP en Tiempo Real
# --------------------------------------------------
print("\n==========================================================")
print("--- EVALUADOR DE CALIDAD DE LLAMADA VOIP EN TIEMPO REAL (0074) ---")
try:
    jitter_usuario = float(input("Ingresa el Jitter en ms de la llamada (ej. 95): "))
    perdida_usuario = float(input("Ingresa el porcentaje de pérdida de paquetes (ej. 14.5): "))

    nuevo_paquete = pd.DataFrame(
        [[jitter_usuario, perdida_usuario]],
        columns=["Jitter_ms", "Perdida_Paquetes_Pct"]
    )
    nuevo_paquete_escalado = scaler.transform(nuevo_paquete)

    prediccion = modelo_semisupervisado.predict(nuevo_paquete_escalado)[0]
    probabilidades = modelo_semisupervisado.predict_proba(nuevo_paquete_escalado)[0]

    print(f"\nResultado para Jitter de {jitter_usuario} ms y pérdida de {perdida_usuario}%:")
    if prediccion == 1:
        print(f"✅ CALIDAD: AUDIO HD / LLAMADA CLARA (Confianza: {probabilidades[1]*100:.1f}%)")
        print("Acción: Mantener ruta de red actual (QoS óptimo).")
    else:
        print(f"⚠️ ALERTA DE RED: CORTES / CONGESTIÓN DETECTADA (Probabilidad: {probabilidades[0]*100:.1f}%)")
        print("Acción: Priorizar tráfico VoIP (QoS) o cambiar de servidor/ruta.")
except ValueError:
    print("Error: Ingresa valores numéricos válidos.")

print("\n==========================================================")
print("Jaquez Andres NC = 0074 | Fecha 2/12/2026")
print("==========================================================")