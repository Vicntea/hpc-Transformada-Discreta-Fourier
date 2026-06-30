.PHONY: all compile clean

all: compile

compile:
	python setup.py build_ext --inplace
	# Copia el archivo generado al directorio raíz /app
	cp build/lib.*/cpu_fft*.so . 2>/dev/null || true
	# Verifica que el módulo se haya generado
	@if [ -f cpu_fft*.so ]; then \
		echo "✓ Módulo cpu_fft compilado exitosamente"; \
	else \
		echo "✗ Error: No se encontró cpu_fft*.so"; \
		exit 1; \
	fi

clean:
	python setup.py clean --all
	rm -f cpu_fft*.pyd cpu_fft*.so
