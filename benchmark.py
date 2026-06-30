
"""
benchmark.py

DFT Benchmark HPC:
- Secuencial vs OpenMP
- Múltiples repeticiones (-n)
- Conversión automática estéreo → mono
- Genera:
    1. benchmark_result.png (tiempos)
    2. spectrogram.png (visualización audio)

Uso:
python benchmark.py song.wav --max-n 2048 --threads 8 -n 5
"""

import argparse
import wave
import numpy as np
import time
import os
import matplotlib.pyplot as plt

try:
    import cpu_fft
except Exception as e:
    raise RuntimeError(
        "No se pudo importar cpu_fft.\n"
        "Compila con: python setup.py build_ext --inplace"
    ) from e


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
# TIMER
# =========================================================
def benchmark(func, data):
    t0 = time.perf_counter()
    result = func(data)
    t1 = time.perf_counter()
    return result, (t1 - t0)


# =========================================================
# ESPECTROGRAMA (LA MEJOR VISUALIZACIÓN)
# =========================================================
def save_spectrogram(signal, sr, output="spectrogram.png"):

    plt.figure(figsize=(10, 5))

    plt.specgram(
        signal,
        NFFT=512,
        Fs=sr,
        noverlap=256
    )

    plt.title("Espectrograma (DFT - señal audio)")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Frecuencia (Hz)")
    plt.colorbar(label="Intensidad")

    plt.savefig(output, dpi=200)
    plt.close()

    print(f"Espectrograma guardado en: {output}")


# =========================================================
# MAIN
# =========================================================
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("wav")
    parser.add_argument("--max-n", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("-n", type=int, default=1)

    args = parser.parse_args()

    print("\n========================================")
    print("DFT BENCHMARK HPC (OpenMP vs Seq)")
    print("========================================\n")

    # ---------------- AUDIO ----------------
    full_data, sr = load_wav_mono(args.wav)

    N = min(args.max_n, len(full_data))
    data = full_data[:N]

    print(f"Archivo        : {args.wav}")
    print(f"Samples usados : {N}")
    print(f"Threads OpenMP : {args.threads}")
    print(f"Repeticiones   : {args.n}\n")

    # ---------------- WARMUP ----------------
    cpu_fft.dft_sequential(data[:128])
    cpu_fft.dft_openmp(data[:128])

    # ---------------- SEQ ----------------
    print("Ejecutando secuencial...")

    os.environ["OMP_NUM_THREADS"] = "1"

    seq_times = []
    out_seq = None

    for i in range(args.n):
        print(f"  seq run {i+1}/{args.n}")
        out_seq, t = benchmark(cpu_fft.dft_sequential, data)
        seq_times.append(t)

    total_seq = sum(seq_times)

    # ---------------- OPENMP ----------------
    print("\nEjecutando OpenMP...")

    os.environ["OMP_NUM_THREADS"] = str(args.threads)

    omp_times = []
    out_omp = None

    for i in range(args.n):
        print(f"  omp run {i+1}/{args.n}")
        out_omp, t = benchmark(cpu_fft.dft_openmp, data)
        omp_times.append(t)

    total_omp = sum(omp_times)

    # ---------------- MÉTRICAS ----------------
    speedup = total_seq / total_omp if total_omp > 0 else float("inf")
    error = np.linalg.norm(np.asarray(out_seq) - np.asarray(out_omp))

    print("\n========================================")
    print("RESULTADOS")
    print("========================================")
    print(f"Tiempo secuencial : {total_seq:.6f} s")
    print(f"Tiempo OpenMP     : {total_omp:.6f} s")
    print(f"Speedup           : {speedup:.3f}x")
    print(f"Error L2          : {error:.6e}")

    # =====================================================
    # 1. GRÁFICO DE TIEMPOS POR RUN
    # =====================================================
    plt.figure(figsize=(10, 5))

    runs = list(range(1, args.n + 1))

    # Secuencial y OpenMP por ejecución
    plt.plot(runs, seq_times, marker='o', linestyle='-', label="Secuencial")
    plt.plot(runs, omp_times, marker='o', linestyle='-', label="OpenMP")

    plt.title(f"DFT Benchmark por ejecución (N={N}, runs={args.n})")
    plt.xlabel("Ejecución")
    plt.ylabel("Tiempo (s)")
    plt.legend()
    plt.grid(True)

    plt.savefig("benchmark_result.png", dpi=200)
    plt.close()

    # =====================================================
    # 2. ESPECTROGRAMA (VISUAL AUDIO REAL)
    # =====================================================
    save_spectrogram(full_data, sr)

    print("\nListo 🚀")


if __name__ == "__main__":
    main()

