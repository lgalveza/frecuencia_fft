# frecuencia_fft

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Monitoreo estructural y de vibraciones del **apilador N°1 (estación E7, CMP)**. El proyecto toma
los datos crudos de acelerómetros, strain gauges e inclinómetros, registrados con Dewesoft (`.dxd`) y
con el portal Senceive, y los procesa para obtener:

- FFT / Welch y *peak-picking* de frecuencias naturales (FDD)
- Análisis Modal Operacional con **SSI-COV** y comparación de formas modales (MAC)
- Seguimiento de frecuencias en el tiempo (*frequency tracking*) frente a la frecuencia de diseño
- Análisis de fatiga con strain gauges (macro y micro ciclos, rainflow)
- **Límites operacionales** μ + kσ de PGA, CAV, frecuencias, inclinación y tensión
- Análisis de eventos puntuales (p. ej. el evento del 24-11-2026)

Es un proyecto de análisis de datos, no una aplicación desplegada. Los flujos de trabajo están en
notebooks de Jupyter, y el paquete `frecuencia_fft/` contiene las funciones que esos notebooks
importan.

---

## Instalación

Requiere **Python 3.11**, **Windows** y [`uv`](https://docs.astral.sh/uv/).

```bash
make requirements     # uv sync: crea/actualiza .venv con las dependencias de uv.lock
```

Si no tienes `make`, ejecuta `uv sync` directamente. Después, selecciona `.venv` como kernel en
Jupyter/VS Code. El paquete se instala en modo editable, así que los notebooks pueden hacer
`from frecuencia_fft.oma import SSi_COV`.

> **Notas**
> - `dwdatareader` (lectura de `.dxd`) y `comtypes` solo funcionan en **Windows**.
> - Algunos notebooks usan paquetes que **no están declarados** en `pyproject.toml`:
>   `ipykernel` (kernel de Jupyter), `requests` (`03_extract_inclinacion.ipynb`) y `openpyxl`
>   (lectura/escritura de `.xlsx`). Instálalos con `uv pip install ipykernel requests openpyxl`
>   hasta que se agreguen a las dependencias.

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

- **Los datos no están en el repositorio.** `data/` (~45 GB en la máquina original: `raw/E7`,
  `processed/E7`, eventos, CSV de Senceive en `external/`) está en `.gitignore`, igual que
  `reports/`, `references/`, `docs/` (salvo `sensor_info_E7.json`), `.venv` y `.env`.
- `frecuencia_fft/config.py` carga `.env` y define las rutas estándar (`PROJ_ROOT`,
  `RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `REPORTS_DIR`, `FIGURES_DIR`, …) relativas a la raíz del
  proyecto. Úsalas en lugar de escribir rutas a mano.
- **Credenciales del portal Senceive** (`03_extract_inclinacion.ipynb`): copia `.env.example` como
  `.env` y completa `GQL_EMAIL` y `GQL_PASSWORD`. No las escribas en el notebook.
- Algunos scripts tienen un bloque de constantes en MAYÚSCULAS al inicio con rutas absolutas
  (`C:\Proyectos\0_data\...`, p. ej. `features/extract_features.py`). **Edita ese bloque según tu
  máquina** antes de ejecutarlos.
- **Convención de nombres:** archivos y mediciones siguen el formato
  `<prefijo>_YYYY_MM_DD_HHMMSS` (p. ej. `E7_2026_05_01_080002`). Varias funciones parsean este
  formato (`copy_and_compress.extract_timestamp`, `plots_tracking_freq.parse_timestamps`,
  `raw_metrics.folder_to_datetime`).
- **Registros Dewesoft:** cada medición de 30 min son 30 archivos `.dxd` de 1 min. Acelerómetros en
  g a 500 Hz (pasa-altos de 1 Hz en el DAQ); strain gauges en microstrain a 10 Hz. El setup del DAQ
  viene embebido en cada `.dxd`.

---

## Flujo de trabajo

Cada notebook combina las etapas de forma explícita; no hay un orquestador central. Los notebooks
numerados en la raíz siguen, aproximadamente, el orden en que se ejecutan.

```
 .dxd (Dewesoft)                    API GraphQL Senceive
        │                                    │
        ▼                                    ▼
 00 Ingesta .dxd → parquet por canal  03 Descarga de inclinación → data/external/*.csv
        │                                    │
        ▼                                    ▼
 01 FDD: rotación, filtrado,          04 Inclinómetros: lectura, detrend, límites
    Welch/FFT, tracking de modos
        │
        ├─► 02 Fatiga (strain gauges): macro/micro ciclos, rainflow
        ├─► 05–08 Límites de acelerómetros (PGA, CAV, frecuencias)
        ├─► 09 Límites de strain gauges
        └─► E  Análisis de evento (por bloques de .dxd)
                     │
                     ▼
 docs/limites_operacionales_E7*.json, reports/ (figuras, CSV, NPZ, presentaciones)
```

### Notebooks

| Notebook | Propósito |
|---|---|
| `00_merge_dxd_channels.ipynb` | Lee lotes de `.dxd`, los concatena y exporta un archivo por canal |
| `01_FDD_main.ipynb` | Flujo principal E7: rotación, filtrado, FFT / *peak-picking* por medición y tracking de frecuencias |
| `02_analisis_fatiga.ipynb` | Strain gauges: tensiones, picos, macro y micro ciclos (rainflow), exporta `reports/fatiga_*.xlsx` |
| `03_extract_inclinacion.ipynb` | Descarga las muestras de inclinación desde la API GraphQL de Senceive |
| `04_Inclinometro.ipynb` | Inclinómetros: lectura, detrend y límites de inclinación (adaptado de `Rutina_Procesa_KMS_v10.m`) |
| `05_limites_acelerometros.ipynb` | Límites estadísticos de PGA, CAV y frecuencias sobre los registros procesados por el FDD |
| `06_limites_PGA_raw.ipynb` | Límites de PGA sobre la señal cruda (v1) |
| `07_limites_CAV_raw.ipynb` | Límites de CAV sobre la señal cruda (v1) |
| `08_limites_frecuencias_raw.ipynb` | Límites de frecuencias (PSD de Welch) sobre la señal cruda (v1) |
| `09_limites_strain_gauges.ipynb` | Límites de tensión μ ± kσ para los 16 strain gauges |
| `E_analisis_para evento.ipynb` | Análisis del evento del 24-11-2026: inclinación, PGA/CAV por minuto, FDD y Δσ de strain gauges |
| `FDD_MLC.ipynb` | Flujo FDD adaptado para Mina Los Colorados (sensores `docs/sensor_info_V1.json`) |
| `notebooks/SSI-COV_MAC_main.ipynb` | OMA con SSI-COV, diagramas de estabilización y MAC |

`frecuencia_fft/oma/OMA.ipynb` y `Oma_acc.ipynb` son borradores antiguos del módulo OMA.

### Paquete `frecuencia_fft/`

| Módulo | Contenido |
|---|---|
| `config.py` | Rutas estándar del proyecto y carga de `.env` |
| `io/merge_dxd_channels.py` | Lectura y unión de archivos Dewesoft `.dxd` |
| `io/copy_and_compress.py` | CLI para copiar/comprimir archivos crudos dentro de ventanas de tiempo |
| `io/evento_dxd.py` | Procesa por bloques 24 h de `.dxd` para un evento (PGA/CAV por minuto, envolvente, señal para FDD) |
| `inclinometro/Read_data.py` | Lectura y corrección de CSV de inclinómetros |
| `rotations/rotations.py` | `apply_rotations()`: rota canales X/Y/Z según ángulos por sensor |
| `filters/filters.py` | `detrend_dataframe`, `butter_filter_df` (portadas desde MATLAB) |
| `oma/Oma_acc.py` | `pwelch_df`, `analyze_fft_dataframe`, coherencia y SNR |
| `oma/SSi_COV.py` | SSI-COV (`ssi_cov_df`, `ssi_cov_mining`) y `calculate_mac` |
| `features/extract_features.py` | Features estadísticas, temporales y espectrales por canal |
| `features/signal_correlation.py` | Auto y correlación cruzada |
| `freq_track/freq_tracking.py` | Filtrado de mediciones, asignación a modos y deltas vs. intervalo de diseño |
| `limits/raw_metrics.py` | PGA, CAV y PSD por medición sobre la señal cruda, con caché incremental |
| `limits/sigma_limits.py` | Límites μ ± kσ (Alerta 2σ, Alarma 3σ, Crítico 4σ), clasificación y tablas |
| `analisis_fatiga/macrociclos.py` | Macro ciclos por histéresis y rainflow (ASTM E1049) |
| `analisis_fatiga/microciclos.py` | Micro ciclos: rainflow de la componente dinámica de la tensión |
| `analisis_fatiga/reader.py` | Utilidades de lectura y FFT para el análisis de fatiga |
| `plots/` | Un módulo por tipo de gráfico: FFT, OMA, SSI-COV, señales, tensiones, límites y tracking |

Las funciones de procesamiento por canal reciben un DataFrame y devuelven otro con las mismas
columnas. Operan sobre las columnas numéricas y dejan intactas las demás. Sigue esa convención si
agregas nuevas.

> `dataset.py`, `modeling/` y `main.py` son el esqueleto de cookiecutter y no tienen lógica
> implementada.

---

## Configuración de sensores y límites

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

Los límites operacionales resultantes están en `docs/limites_operacionales_E7.json` y
`docs/limites_operacionales_E7_V2.json` (la V2 usa los niveles **Precaución** = μ + 4σ,
**Preventivo** = precaución + 0.4 · (crítico − precaución) y **Crítico**, por modelo o literatura).

Otros archivos de referencia en `docs/` son los *query forms* del cliente y los resultados del
modelo SAP2000 (`periods_frequencies.xlsx`, `joint_displacements.xlsx`), que se usan para comparar
los modos medidos con los de diseño. La bibliografía (CAV, fatiga, API de Senceive) está en
`references/`.

---

## Estructura del repositorio

```
├── 00_ … 09_*.ipynb, E_analisis_para evento.ipynb, FDD_MLC.ipynb   <- Notebooks de trabajo
├── notebooks/            <- SSI-COV_MAC_main.ipynb y salidas antiguas (ignoradas)
├── frecuencia_fft/       <- Paquete Python (ver tabla arriba)
├── docs/                 <- Sensores, límites operacionales, SAP2000, query forms, mkdocs
├── references/           <- (ignorado) Bibliografía en PDF
├── reports/              <- (ignorado) Frecuencias por informe, límites, fatiga, eventos, presentaciones
├── data/                 <- (ignorado) raw / interim / processed / external
├── log/                  <- Registro diario de cambios (ver log/README.md)
├── models/               <- Sin uso por ahora
└── pyproject.toml, uv.lock, Makefile
```
