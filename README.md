# Acceso al contenedor
docker exec -it proyecto-hpc-benchmark-1 /bin/bash

# PARA EJECUTAR EL MENÚ PRINCIPAL
docker exec -it proyecto-hpc-benchmark-1 python main_menu.py

# Naive DFT HPC demo (C++ + OpenMP + pybind11 + Ray)

Proyecto educativo para comparar tres implementaciones de DFT naive O(N²):
- **Secuencial** (1 thread)
- **OpenMP** (paralelización multi-core)
- **Ray** (computación distribuida)

## Contenido del proyecto

### Archivos principales
- `cpu_fft.cpp`: Implementación en C++ con pybind11, exporta `dft_sequential` y `dft_openmp`.
- `benchmark.py`: Benchmark secuencial vs OpenMP con archivos WAV.
- `benchmark_comparativo.py`: Benchmark comparativo de las 3 implementaciones (secuencial, OpenMP, Ray).
- `run_experiment.py`: Experimento distribuido con Ray y medición de emisiones (CodeCarbon).
- `main_menu.py`: Menú interactivo para ejecutar todos los experimentos.
- `setup.py`: Para compilar el módulo Python con pybind11 (usa g++/clang; MSVC requiere ajustes).
- `Makefile`: Comandos de conveniencia (Linux / MinGW).
- `graficos.py`: Script para visualizar datos de emisiones guardados en CSV.

### Archivos de ejemplo
- `song.wav`, `song2.wav`, `song3.wav`: Archivos de audio de prueba.
- `emissions.csv`: Datos de emisiones generados por CodeCarbon.

## Compilación (Linux / macOS / Windows with MinGW/g++)

### Requisitos previos
1) Asegúrate de tener instalado:
   - Python (3.8+)
   - pybind11 (`pip install pybind11`)
   - numpy (`pip install numpy`)
   - Un compilador con soporte OpenMP (g++ o clang con OpenMP)

### Compilación

**Opción 1: Usando setup.py**
```bash
python -m pip install --upgrade pip setuptools wheel
python setup.py build_ext --inplace
```

**Opción 2: Usando Makefile**
```bash
make build
```

### Notas sobre Windows/MSVC
- Si usas MSVC (Visual Studio cl), las opciones `-fopenmp` no funcionan. Con MSVC usa `/openmp`.
- Para un build rápido en Windows se recomienda instalar MinGW-w64 (g++) y usar el Makefile o setup.py como arriba.

## Configuración de hilos OpenMP

Controlar el número de hilos OpenMP:

- **Linux/macOS (bash):**
  ```bash
  export OMP_NUM_THREADS=4
  ```

- **Windows PowerShell:**
  ```powershell
  $env:OMP_NUM_THREADS=4
  ```

- **Windows cmd:**
  ```cmd
  set OMP_NUM_THREADS=4
  ```

## Menú de Experimentos

Al ejecutar `python main_menu.py`, se presenta un menú interactivo con las siguientes opciones:

### Opción 1: Test de Consistencia (Validación)
Ejecuta `test_run.py` para verificar que las implementaciones secuencial y OpenMP producen resultados idénticos.
- Compara salidas de `dft_sequential` y `dft_openmp`
- Muestra la diferencia L2 entre ambas implementaciones

### Opción 2: Benchmark (Default N=2048)
Ejecuta `benchmark.py` con configuración por defecto:
- Archivo: `song.wav`
- Samples: 2048
- Threads: 8
- Repeticiones: 1
- Genera: `benchmark_result.png` y `spectrogram.png`

### Opción 3: Benchmark Avanzado (Configurable)
Ejecuta `benchmark.py` con parámetros personalizados:
- Número de muestras (samples)
- Número de threads OpenMP
- Compara secuencial vs OpenMP
- Genera gráficos de tiempos por ejecución

**Uso directo:**
```bash
python benchmark.py song.wav --max-n 2048 --threads 8 -n 5
```

### Opción 4: Benchmark Distribuido con Ray
Ejecuta `run_experiment.py` para probar la implementación distribuida con Ray:
- **Entrada**: Datos aleatorios de 2048 muestras (NO usa archivos WAV)
- **Ejecución**: 1 vez
- **Métricas**: Tiempo de ejecución y emisiones de CO2 (CodeCarbon)
- **Salida**: `emissions.csv` con los resultados
- **Nota**: Utiliza `cpu_fft.dft_openmp` de forma distribuida a través de Ray

### Opción 5: Benchmark Comparativo (NUEVO)
Ejecuta `benchmark_comparativo.py` para comparar las 3 implementaciones secuencialmente:
- **Entrada**: Archivo WAV (ej: `song.wav`)
- **Métodos comparados**:
  1. Secuencial (1 thread)
  2. OpenMP (threads configurables)
  3. Ray (distribuido + threads OpenMP)
- **Parámetros configurables**:
  - Número de muestras
  - Threads OpenMP (se aplica a OpenMP y Ray, ya que Ray usa `dft_openmp` internamente)
  - Repeticiones por método (para mayor precisión)
- **Salida**:
  - Gráfico comparativo en `gráficos/comparativo_tiempos_{N}samples_{timestamp}.png`
  - Tiempos promedio y speedup de cada método
  - Error L2 vs la implementación secuencial (verificación de corrección)

**Nota importante**: Ray ejecuta `cpu_fft.dft_openmp` de forma distribuida, por lo que también respeta la configuración de `OMP_NUM_THREADS`. Los 3 métodos usan la misma cantidad de threads para una comparación justa.

**Uso directo:**
```bash
python benchmark_comparativo.py song.wav --max-n 2048 --threads 8 -n 3
```

**Gráfico generado:**
- **Subplot izquierdo**: Gráfico de barras con tiempos promedio de cada método
- **Subplot derecho**: Tiempos por ejecución (líneas con marcadores)
- **Ruta**: `gráficos/comparativo_tiempos_{N}samples_{YYYYMMDD_HHMMSS}.png`

## Ejecutar benchmarks individuales

### Benchmark secuencial vs OpenMP
```bash
python benchmark.py song.wav
python benchmark.py song.wav --max-n 4096 --threads 4 -n 10
```

### Benchmark comparativo (3 métodos)
```bash
python benchmark_comparativo.py song.wav --max-n 2048 --threads 8 -n 3
```

### Experimento con Ray
```bash
python run_experiment.py
```

### Visualizar emisiones
```bash
python graficos.py
```

## Resultados generados

### Imágenes
- `benchmark_result.png`: Tiempos de ejecución secuencial vs OpenMP
- `spectrogram.png`: Espectrograma del audio procesado
- `gráficos/comparativo_tiempos_*.png`: Gráfico comparativo de los 3 métodos
- `gráficos/emissions_per_execute.png`: Emisiones por ejecución
- `gráficos/energy_consumption.png`: Energía consumida
- `gráficos/execute_duration.png`: Duración de ejecuciones
- `gráficos/cpuPower_vs_emissions.png`: Relación entre potencia CPU y emisiones
- `gráficos/cpuEnergy_vs_ramEnergy.png`: Comparación energía CPU vs RAM
- `gráficos/evolution_emissions_in_time.png`: Evolución temporal de emisiones

### Datos
- `emissions.csv`: Datos de emisiones de CO2, energía y duración

## Consejos

- La DFT naive es O(N²). Para N grande (p.ej. > 65536) puede tardar muchísimo. Usa archivos cortos o recorta las muestras.
- `dft_openmp` paraleliza el bucle sobre los bins de salida k. El speedup depende de número de núcleos, costo por bin y overheads.
- Para resultados más confiables, usa múltiples repeticiones (`-n 5` o más) y promedia los tiempos.
- Ray tiene overhead de inicialización; para N pequeños puede ser más lento que OpenMP.

## Fórmula DFT implementada

```
X_k = Σ_{n=0}^{N-1} x_n * e^{-i 2π k n / N}
```

## Propósito académico/HPC

Comparar tiempos y comportamiento de tres enfoques de computación en CPU:
- **Secuencial**: Baseline para comparación
- **OpenMP**: Paralelización shared-memory multi-core
- **Ray**: Distribución de tareas en cluster (aunque en contenedor funciona en single-node)
