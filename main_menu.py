import os
import subprocess
import sys

def run_script(cmd):
    """Ejecuta un comando en la shell del contenedor."""
    subprocess.run(cmd, shell=True)

def main():
    while True:
        print("\n--- MENU DE EXPERIMENTOS HPC ---")
        print("1. Ejecutar Test de Consistencia (Validación)")
        print("2. Ejecutar Benchmark (Default N=2048)")
        print("3. Ejecutar Benchmark Avanzado (Configurable)")
        print("4. Ejecutar Benchmark Distribuido con Ray")
        print("5. Benchmark Comparativo (Secuencial vs OpenMP vs Ray)")
        print("0. Salir (Detiene el contenedor)")
        
        choice = input("\nSeleccione una opción: ")
        
        if choice == '1':
            run_script("python test_run.py")
        
        elif choice == '2':
            run_script("python benchmark.py song.wav")
        
        elif choice == '3':
            n = input("N (samples) [Default 2048]: ") or "2048"
            t = input("Threads [Default 8]: ") or "8"
            run_script(f"python benchmark.py song.wav --max-n {n} --threads {t}")
        
        elif choice == '4':
            print("Ejecutando experimento con Ray...")
            # Asegúrate de que run_experiment.py esté en la misma carpeta
            run_script("python run_experiment.py")
        
        elif choice == '5':
            print("\n--- BENCHMARK COMPARATIVO ---")
            wav = input("Archivo WAV [Default song.wav]: ") or "song.wav"
            n = input("N (samples) [Default 2048]: ") or "2048"
            t = input("Threads OpenMP [Default 8]: ") or "8"
            runs = input("Repeticiones por método [Default 3]: ") or "3"
            print("\nEjecutando benchmark comparativo...")
            run_script(f"python benchmark_comparativo.py {wav} --max-n {n} --threads {t} -n {runs}")
        
        elif choice == '0':
            print("Cerrando contenedor...")
            sys.exit(0)
        
        else:
            print("Opción inválida, intente de nuevo.")

if __name__ == "__main__":
    main()