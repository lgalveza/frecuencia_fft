# Registro de cambios del proyecto

Esta carpeta guarda un resumen de cada modificación de archivos hecha en el proyecto.

## Convención

- Un archivo por día: `AAAA-MM-DD.md`.
- Dentro de cada archivo, una entrada por tarea, con el siguiente formato:
  - **Solicitud**: qué se pidió.
  - **Archivos creados / modificados / eliminados**: cada uno con su ruta relativa a la raíz del proyecto.
  - **Resumen**: qué se hizo y por qué.
  - **Pendientes / observaciones**: lo que queda abierto o hay que tener presente.
- Los archivos temporales y los scripts auxiliares fuera del proyecto no se registran.
- Los commits de git se registran solo cuando se hacen.

## Índice

| Fecha | Entradas |
|---|---|
| [2026-11-17](2026-11-17.md) | 1) Límites de acelerómetros procesados (`05_limites_acelerometros.ipynb`) · 2) Límites v1 con señal cruda, separados en 3 notebooks (PGA, CAV, frecuencias) y creación de esta carpeta `log/` |
| [2026-11-18](2026-11-18.md) | 1) Media y desviación estándar por período de inclinación (`04_Inclinometro.ipynb`) · 2) PGA sin filtro de banda en `06_limites_PGA_raw.ipynb` · 3) 15 canales de aceleración en los notebooks 06–08 · 4) Color fijo por dirección en `04_Inclinometro.ipynb` · 5) Paso intermedio SAP2000 → `TABLA` en `notebooks/ConexionCarguio_API.ipynb` · 6) Flujo SAP2000 → IDEA ejecutable para la correa 2741 |
| [2026-11-19](2026-11-19.md) | 1) Puesta en marcha de `02_analisis_fatiga.ipynb` (ruta `data/processed/E7`, celda de picos en formato largo) · 2) Resumen de micro ciclos (`microciclos.py`) |
