"""
benchmark_comparativo.py

Benchmark comparativo de 3 implementaciones DFT:
- Secuencial (1 thread)
- OpenMP (threads configurables)
- Ray (distribuido)

Ejecuta las 3 versiones con la MISMA entrada y compara tiempos.
Genera un gráfico comparativo guardado en gráficos/comparativo_tiempos.png

Uso:
python benchmark_comparativo.py song.wav --max-n 2048 --threads 8 -n 3
"""

import argparse
import wave
import numpy as np
import time
import os
import sys
import matplotlib.pyplot as plt
from datetime import datetime

# Agregar directorio actual al path
sys.path.append(os.getcwd())

try:
    import cpu_fft
except Exception as e:
    raise RuntimeError(
        "No se pudo importar cpu_fft.\n"
        "Compila con: python setup.py build_ext --inplace"
    ) from e

import ray
from codecarbon import OfflineEmissionsTracker


# =========================================================
# CARGA DE AUDIO (MONO + ESTÉREO)
# =========================================================
def load_wav_mono(path):
    with wave.open(path, 'rb') as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth != 2:
        raise RuntimeError("Solo WAV 16-bit PCM soportado")

    data = np.frombuffer(raw, dtype=np.int16)

    # MONO
    if nchannels == 1:
        pass
    # ESTÉREO → MONO
    elif nchannels == 2:
        data = data.reshape(-1, 2)
        data = data.mean(axis=1)
    else:
        raise RuntimeError(f"Canales no soportados: {nchannels}")

    data = data.astype(np.float64) / 32768.0
    return data, framerate


# =========================================================
# BENCHMARK INDIVIDUAL
# =========================================================
def benchmark_func(func, data, n_runs=1):
    """Ejecuta una función n veces y retorna tiempos y resultado final."""
    times = []
    result = None
    
    for i in range(n_runs):
        t0 = time.perf_counter()
        result = func(data)
        t1 = time.perf_counter()
        times.append(t1 - t0)
        print(f"  Run {i+1}/{n_runs}: {times[-1]:.6f} s")
    
    return result, times


# =========================================================
# RAY REMOTE FUNCTION
# =========================================================
@ray.remote
def run_dft_ray(data):
    """Función remota para Ray que ejecuta DFT OpenMP."""
    return cpu_fft.dft_openmp(data)


# =========================================================
# MAIN
# =========================================================
def main():
    parser = argparse.ArgumentParser(
        description="Benchmark comparativo: Secuencial vs OpenMP vs Ray"
    )
    parser.add_argument("wav", help="Archivo WAV de entrada")
    parser.add_argument("--max-n", type=int, default=2048, help="Número de muestras (default: 2048)")
    parser.add_argument("--threads", type=int, default=8, help="Threads OpenMP (default: 8)")
    parser.add_argument("-n", type=int, default=3, help="Repeticiones por método (default: 3)")
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("BENCHMARK COMPARATIVO: Secuencial vs OpenMP vs Ray")
    print("="*60 + "\n")
    
    # ---------------- CARGA DE DATOS ----------------
    print(f"Cargando archivo: {args.wav}")
    full_data, sr = load_wav_mono(args.wav)
    N = min(args.max_n, len(full_data))
    data = full_data[:N]
    
    print(f"Samples usados    : {N}")
    print(f"Threads OpenMP    : {args.threads}")
    print(f"Repeticiones      : {args.n}\n")
    
    # ---------------- WARMUP ----------------
    print("Warmup (pequeña muestra)...")
    cpu_fft.dft_sequential(data[:128])
    cpu_fft.dft_openmp(data[:128])
    print("Warmup completado.\n")
    
    # =========================================================
    # 1. SECUENCIAL
    # =========================================================
    print("-" * 60)
    print("1. Ejecutando SECUENCIAL (1 thread)...")
    print("-" * 60)
    os.environ["OMP_NUM_THREADS"] = "1"
    
    seq_result, seq_times = benchmark_func(cpu_fft.dft_sequential, data, args.n)
    total_seq = sum(seq_times)
    avg_seq = total_seq / len(seq_times)
    
    print(f"\nTiempo secuencial promedio: {avg_seq:.6f} s")
    print(f"Tiempo secuencial total  : {total_seq:.6f} s\n")
    
    # =========================================================
    # 2. OPENMP
    # =========================================================
    print("-" * 60)
    print(f"2. Ejecutando OPENMP ({args.threads} threads)...")
    print("-" * 60)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    
    omp_result, omp_times = benchmark_func(cpu_fft.dft_openmp, data, args.n)
    total_omp = sum(omp_times)
    avg_omp = total_omp / len(omp_times)
    
    print(f"\nTiempo OpenMP promedio: {avg_omp:.6f} s")
    print(f"Tiempo OpenMP total  : {total_omp:.6f} s\n")
    
    # =========================================================
    # 3. RAY
    # =========================================================
    print("-" * 60)
    print(f"3. Ejecutando RAY (distribuido) con {args.threads} threads...")
    print("-" * 60)
    
    # Configurar threads para Ray (usa dft_openmp internamente)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    
    # Inicializar Ray
    ray.init(ignore_reinit_error=True)
    
    ray_times = []
    ray_result = None
    
    for i in range(args.n):
        print(f"  Run {i+1}/{args.n}...")
        t0 = time.perf_counter()
        result_ref = run_dft_ray.remote(data)
        ray_result = ray.get(result_ref)
        t1 = time.perf_counter()
        ray_times.append(t1 - t0)
        print(f"  Run {i+1}/{args.n}: {ray_times[-1]:.6f} s")
    
    total_ray = sum(ray_times)
    avg_ray = total_ray / len(ray_times)
    
    print(f"\nTiempo Ray promedio: {avg_ray:.6f} s")
    print(f"Tiempo Ray total  : {total_ray:.6f} s\n")
    
    # Cerrar Ray
    ray.shutdown()
    
    # =========================================================
    # RESULTADOS
    # =========================================================
    print("\n" + "="*60)
    print("RESULTADOS COMPARATIVOS")
    print("="*60)
    print(f"Secuencial (1 thread) : {avg_seq:.6f} s (promedio)")
    print(f"OpenMP ({args.threads} threads) : {avg_omp:.6f} s (promedio)")
    print(f"Ray (distribuido)     : {avg_ray:.6f} s (promedio)")
    
    speedup_omp = total_seq / total_omp if total_omp > 0 else float("inf")
    speedup_ray = total_seq / total_ray if total_ray > 0 else float("inf")
    
    print(f"\nSpeedup OpenMP: {speedup_omp:.3f}x")
    print(f"Speedup Ray   : {speedup_ray:.3f}x")
    
    # Verificar corrección (diferencias numéricas)
    error_omp = np.linalg.norm(np.asarray(seq_result) - np.asarray(omp_result))
    error_ray = np.linalg.norm(np.asarray(seq_result) - np.asarray(ray_result))
    
    print(f"\nError L2 (vs secuencial):")
    print(f"  OpenMP: {error_omp:.6e}")
    print(f"  Ray   : {error_ray:.6e}")
    
    # =========================================================
    # GRÁFICO COMPARATIVO
    # =========================================================
    print("\n" + "-" * 60)
    print("Generando gráfico comparativo...")
    print("-" * 60)
    
    # Crear directorio gráficos si no existe
    os.makedirs("gráficos", exist_ok=True)
    
    # Nombre con timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"gráficos/comparativo_tiempos_{N}samples_{timestamp}.png"
    
    # Crear figura con subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Subplot 1: Tiempos promedio (barras)
    ax1 = axes[0]
    metodos = ['Secuencial\n(1 thread)', f'OpenMP\n({args.threads} threads)', 'Ray\n(distribuido)']
    tiempos_promedio = [avg_seq, avg_omp, avg_ray]
    colores = ['#e74c3c', '#3498db', '#2ecc71']
    
    bars = ax1.bar(metodos, tiempos_promedio, color=colores, edgecolor='black', linewidth=1.2)
    ax1.set_ylabel('Tiempo (s)', fontsize=12)
    ax1.set_title(f'Tiempo Promedio por Método (N={N}, runs={args.n})', fontsize=13, fontweight='bold')
    ax1.grid(True, axis='y', alpha=0.3)
    
    # Agregar valores en las barras
    for bar, tiempo in zip(bars, tiempos_promedio):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{tiempo:.4f}s',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Subplot 2: Tiempos por ejecución (líneas)
    ax2 = axes[1]
    runs = list(range(1, args.n + 1))
    
    ax2.plot(runs, seq_times, marker='o', linestyle='-', linewidth=2, 
             label='Secuencial', color='#e74c3c', markersize=8)
    ax2.plot(runs, omp_times, marker='s', linestyle='-', linewidth=2, 
             label=f'OpenMP ({args.threads} threads)', color='#3498db', markersize=8)
    ax2.plot(runs, ray_times, marker='^', linestyle='-', linewidth=2, 
             label='Ray', color='#2ecc71', markersize=8)
    
    ax2.set_xlabel('Ejecución', fontsize=12)
    ax2.set_ylabel('Tiempo (s)', fontsize=12)
    ax2.set_title(f'Tiempo por Ejecución (N={N})', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(runs)
    
    # Ajustar layout
    plt.tight_layout()
    
    # Guardar
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    # Ruta absoluta
    abs_path = os.path.abspath(output_path)
    
    print(f"\n✓ Gráfico guardado en: {abs_path}")
    print(f"  Ruta relativa: {output_path}")
    
    print("\n" + "="*60)
    print("BENCHMARK COMPARATIVO FINALIZADO")
    print("="*60 + "\n")
    
    return {
        'secuencial': {'promedio': avg_seq, 'total': total_seq, 'tiempos': seq_times},
        'openmp': {'promedio': avg_omp, 'total': total_omp, 'tiempos': omp_times},
        'ray': {'promedio': avg_ray, 'total': total_ray, 'tiempos': ray_times},
        'grafico': abs_path
    }


if __name__ == "__main__":
    main()