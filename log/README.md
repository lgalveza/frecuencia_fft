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
| [2026-11-20](2026-11-20.md) | 1) Resultados y límites de PGA (señal completa y 0.5–30 Hz) en `IDIEM Status estructuras.pptx` · 2) CAV de la señal completa en `07_limites_CAV_raw.ipynb` (`cav_sin_filtro()`) y resultados de CAV en la presentación · 3) Tabla de límites de inclinación (`04_Inclinometro.ipynb`) y diapositivas de inclinación · 4) Límites de tensión de strain gauges (`09_limites_strain_gauges.ipynb`) y diapositivas |
| [2026-11-23](2026-11-23.md) | 1) Límite unificado de variación de inclinación (`04_Inclinometro.ipynb`) · 2) Diapositivas del límite unificado en `IDIEM Status estructuras.pptx` · 3) Mención en la diapositiva 16 · 4) Límite de cambio de media (offset) de inclinación · 5) Diapositivas del límite de offset · 6) Límites de inclinación desde el 01-jul · 7) Espectro FDD con todos los límites de frecuencia (`05_limites_acelerometros.ipynb`) · 8) Espectro por sensor y figuras del procesamiento · 9) Exclusión de múltiplos de 1.2 Hz de los límites de frecuencia · 10) Límites de frecuencia en `IDIEM Status estructuras.pptx` |
| [2026-11-24](2026-11-24.md) | 1) Análisis de evento del apilador (24-11-2026 08:50–08:55): inclinómetros y diferencias en `E_analisis_para evento.ipynb` · 2) Acelerómetros del evento: PGA/CAV por minuto y frecuencias FDD · 3) Strain gauges del evento: cambio de offset y Δσ · 4) Figura de offset solo después − antes |
| [2026-11-25](2026-11-25.md) | 1) Límites operacionales de PGA, CAV, inclinación y tensión en `docs/limites_operacionales_E7.json` · 2) Límite unificado de inclinación con 4σ y límite unificado de inclinación relativa · 3) Detrend de las lecturas de inclinación y límites desde el detrend · 4) Diapositivas del análisis con detrend · 5) Análisis de evento con la etapa 2 (24-11 18:15–18:40) y procesamiento por bloques de 24 h de `.dxd` · 6) Variación de tensión de los SG en 24 h · 7) Variación de inclinación en 24 h · 8) Presentación del evento · 9) Límite de offset de la inclinación relativa · 10) `procesar_sensores` sin relleno con 0 · 11) Metodología de los límites con detrend · 12) Límites operacionales regenerados con los niveles Precaución / Preventivo / Crítico |
| [2026-11-30](2026-11-30.md) | 1) Muestra de .dxd y setup del DAQ (`Claude outputs/dxd_muestra_E7/`) para verificar unidades y muestreo · 2) Revisión para compartir la carpeta y actualización del `README.md` · 3) Credenciales de Senceive movidas a `.env` · 4) Historial de git sin la contraseña y .zip para compartir |
