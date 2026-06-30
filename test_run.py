import numpy as np
import sys

try:
    import cpu_fft
except Exception as e:
    print("Import failed:", e)
    sys.exit(2)

arr = np.arange(8, dtype=np.float64)
print("input:", arr)
out_seq = cpu_fft.dft_sequential(arr)
out_omp = cpu_fft.dft_openmp(arr)
print("seq[0]:", out_seq[0])
print("omp[0]:", out_omp[0])
diff = np.linalg.norm(np.asarray(out_seq) - np.asarray(out_omp))
print("L2 diff:", diff)
