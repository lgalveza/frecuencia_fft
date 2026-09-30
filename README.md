# frecuencia_fft

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Monitoreo estructural y de vibraciones del **apilador N°1 (estación E7, CMP)**. El proyecto toma
datos crudos de acelerómetros, strain gauges e inclinómetros, registrados con Dewesoft (`.dxd`) y
loggers Senseive, y los procesa para obtener resultados en el dominio de la frecuencia y de
análisis modal:

- FFT / Welch y *peak-picking* de frecuencias naturales (FDD)
- Análisis Modal Operacional con **SSI-COV** y comparación de formas modales (MAC)
- Seguimiento de frecuencias en el tiempo (*frequency tracking*) frente a la frecuencia de diseño
- Análisis de fatiga con strain gauges y límites de inclinación

Es un proyecto de análisis de datos, no una aplicación desplegada. Los flujos de trabajo están en
notebooks de Jupyter, y el paquete `frecuencia_fft/` contiene las funciones que esos notebooks
importan.

---

## Instalación

Requiere **Python 3.11** y [`uv`](https://docs.astral.sh/uv/).

```bash
make requirements     # uv sync: crea/actualiza .venv con las dependencias de uv.lock
```

Después, selecciona `.venv` como kernel en Jupyter/VS Code. El paquete se instala en modo
editable, así que los notebooks pueden hacer `from frecuencia_fft.oma import SSi_COV`.

> **Nota:** `dwdatareader` (lectura de `.dxd`) y `comtypes` solo funcionan en **Windows**.

### Otros comandos

| Comando        | Qué hace                                         |
|----------------|--------------------------------------------------|
| `make lint`    | `ruff format --check` + `ruff check`             |
| `make format`  | `ruff check --fix` + `ruff format`               |
| `make clean`   | Borra `__pycache__` y `*.pyc`                    |

No hay tests automatizados. Para validar un cambio, vuelve a correr el notebook correspondiente y
revisa las figuras/CSV generados.

---

## Datos y configuración

- `data/`, `.venv` y `.env` están en `.gitignore`: **los datos nunca se suben al repositorio**.
- `frecuencia_fft/config.py` carga `.env` y define las rutas estándar (`RAW_DATA_DIR`,
  `PROCESSED_DATA_DIR`, `REPORTS_DIR`, `FIGURES_DIR`, …) relativas a la raíz del proyecto. Úsalas
  en lugar de escribir rutas a mano.
- Algunos scripts (`frecuencia_fft/io`, `frecuencia_fft/features`) tienen un bloque de constantes
  en MAYÚSCULAS al inicio, con rutas absolutas como `C:\Proyectos\0_data\...`. **Edita ese bloque
  según tu máquina** antes de ejecutarlos.
- **Convención de nombres:** archivos y mediciones siguen el formato
  `<prefijo>_YYYY_MM_DD_HHMMSS` (p. ej. `E7_2026_05_01_080002`). Varias funciones parsean este
  formato (`copy_and_compress.extract_timestamp`, `plots_tracking_freq.parse_timestamps`).

---

## Flujo de trabajo

Cada notebook combina las etapas de forma explícita; no hay un orquestador central.

```
 .dxd / CSV Senseive
        │
        ▼
 1. Ingesta            io/merge_dxd_channels.py, inclinometro/Read_data.py
        │               → parquet/csv por canal
        ▼
 2. Rotación           rotations/rotations.py + docs/sensor_info_*.json
        │               → ejes de sensores a marco global
        ▼
 3. Filtrado           filters/filters.py (detrend, Butterworth)
        │
        ▼
 4. Análisis           oma/Oma_acc.py  (Welch, FFT peak-picking, coherencia)
        │               oma/SSi_COV.py  (SSI-COV, MAC)
        ▼
 5. Tracking           freq_track/freq_tracking.py
        │               → modos por medición, % desviación vs. diseño
        ▼
 6. Gráficos/reportes  plots/*.py → reports/, notebooks/figures/
```

### Notebooks

| Notebook | Propósito |
|---|---|
| `00_merge_dxd_channels.ipynb` | Lee lotes de `.dxd`, los concatena y exporta un archivo por canal |
| `notebooks/FDD_main.ipynb` | FFT / *peak-picking* por medición y tracking de frecuencias (flujo principal E7) |
| `notebooks/SSI-COV_MAC_main.ipynb` | OMA con SSI-COV, diagramas de estabilización y MAC |
| `FDD_MLC.ipynb` | Flujo FDD adaptado para Mina Los Colorados (sensores `docs/sensor_info_V1.json`) |
| `analisis_fatiga.ipynb` | Strain gauges: ventaneo, tensiones máx/mín, FFT y picos |
| `notebooks/Strain_gauge.ipynb` | Exploración de señales de strain gauges |
| `notebooks/Inclinometro.ipynb` | Inclinómetros Senseive y límites (adaptado de `Rutina_Procesa_KMS_v10.m`) |

### Paquete `frecuencia_fft/`

| Módulo | Contenido |
|---|---|
| `io/merge_dxd_channels.py` | Lectura y unión de archivos Dewesoft `.dxd` |
| `io/copy_and_compress.py` | CLI para copiar/comprimir archivos crudos dentro de ventanas de tiempo |
| `inclinometro/Read_data.py` | Lectura y corrección de CSV de inclinómetros |
| `rotations/rotations.py` | `apply_rotations()`: rota canales X/Y/Z según ángulos por sensor |
| `filters/filters.py` | `detrend_dataframe`, `butter_filter_df` (portadas desde MATLAB) |
| `oma/Oma_acc.py` | `pwelch_df`, `analyze_fft_dataframe`, coherencia y SNR |
| `oma/SSi_COV.py` | SSI-COV (`ssi_cov_df`, `ssi_cov_mining`) y `calculate_mac` |
| `features/extract_features.py` | Features estadísticas, temporales y espectrales por canal |
| `features/signal_correlation.py` | Auto y correlación cruzada |
| `freq_track/freq_tracking.py` | Filtrado de mediciones, asignación a modos y deltas vs. intervalo de diseño |
| `analisis_fatiga/reader.py` | Utilidades de lectura y FFT para el análisis de fatiga |
| `plots/` | Un módulo por tipo de gráfico: FFT, OMA, SSI-COV, señales, tensiones y tracking |

Las funciones de procesamiento por canal reciben un DataFrame y devuelven otro con las mismas
columnas. Operan sobre las columnas numéricas y dejan intactas las demás. Sigue esa convención si
agregas nuevas.

> `dataset.py` y `modeling/` son el esqueleto de cookiecutter y todavía no tienen lógica
> implementada.

---

## Configuración de sensores

La geometría de montaje de cada acelerómetro se guarda en JSON, no en el código:

- `docs/sensor_info_E7.json`: apilador N°1 (estación E7)
- `docs/sensor_info_V1.json`: estaciones E1–E6, usado por `FDD_MLC.ipynb` (Mina Los Colorados)

```json
{
  "E7": {
    "LW440872": {
      "directions": ["LW440872-X", "LW440872-Y", "LW440872-Z"],
      "alpha": 0, "beta": 0, "gamma": 35,
      "theta_x": 0, "theta_y": 0, "theta_z": 182
    }
  }
}
```

`alpha/beta/gamma` y `theta_x/y/z` son dos etapas de rotación compuestas, y `apply_rotations()`
las aplica en ese orden.

Otros archivos de referencia en `docs/` son los *query forms* del cliente y los resultados del
modelo SAP2000 (`periods_frequencies.xlsx`, `joint_displacements.xlsx`). Estos últimos se usan
para comparar los modos medidos con los de diseño.

---

## Estructura del repositorio

```
├── 00_merge_dxd_channels.ipynb, FDD_MLC.ipynb, analisis_fatiga.ipynb
├── notebooks/            <- Notebooks principales (FDD, SSI-COV, inclinómetro, strain gauge)
│   ├── figures/          <- (ignorado) PNG de ventanas FFT por medición
│   ├── Inclinacion/      <- (ignorado) salidas de inclinómetro
│   ├── limites/          <- (ignorado) salidas de límites
│   └── Reporte_Estructuras/ <- (ignorado) figuras para informes
├── frecuencia_fft/       <- Paquete Python (ver tabla arriba)
├── docs/                 <- Configuración de sensores, resultados SAP2000, query forms, mkdocs
├── reports/              <- Frecuencias por informe (freqs_informe_*.csv / *.npz) y figuras
├── data/                 <- (ignorado) raw / interim / processed / external
├── models/               <- Sin uso por ahora
├── pyproject.toml, uv.lock, Makefile
└── CLAUDE.md             <- Guía para asistentes de código
```
