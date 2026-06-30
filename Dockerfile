# Cambia 3.9 por 3.11 o 3.12
FROM python:3.11-slim

# Instala compiladores necesarios y dependencias del sistema
RUN apt-get update && apt-get install -y \
    g++ \
    make \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Actualiza pip primero
RUN pip install --upgrade pip

# Copia el archivo de requerimientos
COPY requirements.txt .

# Instala las dependencias sin caché
RUN pip install --no-cache-dir -r requirements.txt

# Copia el resto de tu código
COPY . .

# Da permisos de ejecución al entrypoint
RUN chmod +x entrypoint.sh

# Limpia compilaciones anteriores y compila la extensión C++
RUN make clean && make compile && ls -la cpu_fft*.so

# Punto de entrada para el menú
CMD ["python", "main_menu.py"]
