#!/bin/bash
set -e

echo "=== Iniciando contenedor HPC ==="
echo "Compilando módulo cpu_fft..."

# Compilar el módulo C++
make compile

echo "✓ Módulo compilado exitosamente"
echo "=== Iniciando menú principal ==="

# Ejecutar el menú principal
python main_menu.py