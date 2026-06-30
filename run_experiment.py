import sys
import os
# Agregar el directorio actual al path de Python ANTES de importar cpu_fft
sys.path.append(os.getcwd())

import ray
from codecarbon import OfflineEmissionsTracker
import psutil
import time
import numpy as np
import cpu_fft # Tu módulo compilado
# ... el resto de tu código igual ...
# Iniciar Ray
ray.init(ignore_reinit_error=True)

@ray.remote
def run_dft_task(data):
    # Llama a tu módulo cpu_fft (asegúrate de que esté importado)
    return cpu_fft.dft_openmp(data)

# 1. Crear datos de prueba (o cargar un WAV si prefieres)
# Aquí generamos una señal sintética de 2048 muestras
N = 2048
data = np.random.random(N).astype(np.float64)

# 2. Configurar el tracker de energía
tracker = OfflineEmissionsTracker(country_iso_code="CHL", output_dir="/app")
tracker.start()

print(f"Ejecutando DFT con Ray sobre {N} muestras...")

# 3. Ejecución
start_time = time.time()
result_ref = run_dft_task.remote(data)
result = ray.get(result_ref)
end_time = time.time()

# 4. Finalizar
emissions = tracker.stop()

print(f"--- Experimento finalizado ---")
print(f"Tiempo: {end_time - start_time:.4f} segundos")
print(f"Resultados guardados en emissions.csv")