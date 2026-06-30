import pandas as pd
import matplotlib.pyplot as plt

# =========================
# Cargar datos
# =========================
df = pd.read_csv("emissions.csv")

# Convertir timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Crear índice de ejecución
df["run_number"] = range(1, len(df) + 1)

# =========================
# Estadísticas generales
# =========================
print("\n========== RESUMEN ==========")

print(f"Cantidad de ejecuciones: {len(df)}")

print(f"""
Promedio duración:
{df['duration'].mean():.4f} s
""")

print(f"""
Promedio emisiones:
{df['emissions'].mean():.10f} kg CO2eq
""")

print(f"""
Promedio energía:
{df['energy_consumed'].mean():.10f} kWh
""")

# =========================
# Configuración visual
# =========================
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["font.size"] = 11

# =========================================================
# 1. EMISIONES POR EJECUCIÓN
# =========================================================
plt.figure()

plt.plot(
    df["run_number"],
    df["emissions"],
    marker="o",
    linewidth=2
)

plt.axhline(
    df["emissions"].mean(),
    linestyle="--",
    label=f"Promedio = {df['emissions'].mean():.2e}"
)

plt.title("Emisiones por ejecución")
plt.xlabel("Ejecución")
plt.ylabel("kg CO2eq")

plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

# =========================================================
# 2. ENERGÍA CONSUMIDA
# =========================================================
plt.figure()

plt.bar(
    df["run_number"],
    df["energy_consumed"]
)

plt.axhline(
    df["energy_consumed"].mean(),
    linestyle="--",
    label=f"Promedio = {df['energy_consumed'].mean():.2e}"
)

plt.title("Energía consumida")
plt.xlabel("Ejecución")
plt.ylabel("kWh")

plt.grid(True, axis="y")
plt.legend()

plt.tight_layout()
plt.show()

# =========================================================
# 3. DURACIÓN
# =========================================================
plt.figure()

plt.plot(
    df["run_number"],
    df["duration"],
    marker="o",
    linewidth=2
)

plt.axhline(
    df["duration"].mean(),
    linestyle="--",
    label=f"Promedio = {df['duration'].mean():.2f} s"
)

plt.title("Duración de ejecuciones")
plt.xlabel("Ejecución")
plt.ylabel("Segundos")

plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

# =========================================================
# 4. CPU POWER VS EMISIONES
# =========================================================
plt.figure()

plt.scatter(
    df["cpu_power"],
    df["emissions"],
    s=80
)

plt.title("CPU Power vs Emisiones")
plt.xlabel("CPU Power")
plt.ylabel("Emisiones")

plt.grid(True)

plt.tight_layout()
plt.show()

# =========================================================
# 5. CPU ENERGY VS RAM ENERGY
# =========================================================
plt.figure()

plt.plot(
    df["run_number"],
    df["cpu_energy"],
    marker="o",
    label="CPU Energy"
)

plt.plot(
    df["run_number"],
    df["ram_energy"],
    marker="o",
    label="RAM Energy"
)

plt.title("CPU Energy vs RAM Energy")
plt.xlabel("Ejecución")
plt.ylabel("Energía")

plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

# =========================================================
# 6. EMISIONES EN EL TIEMPO
# =========================================================
plt.figure()

plt.plot(
    df["timestamp"],
    df["emissions"],
    marker="o",
    linewidth=2
)

plt.title("Evolución temporal de emisiones")
plt.xlabel("Tiempo")
plt.ylabel("Emisiones")

plt.grid(True)

plt.tight_layout()
plt.show()

print("\nGráficos generados correctamente.")
