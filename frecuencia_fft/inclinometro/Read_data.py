#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Nombre del módulo
=================

Este archivo se encarga de leer datos de temperatura desde archivos .csv entregados desde
la página de Senseive y procesarlos para su análisis y visualización.

Author
------
LGA

Created
-------
2026-01-20

Example
-------
Ejemplo básico de uso:

>>> import Read_data
>>> data_frame  = funcion_principal(10)
>>> print(resultado)
"""

# =========================
# Imports
# =========================
import os
import glob
import pandas as pd

# =========================
# Constantes / Parámetros
# =========================
path_files=r'00_DATA\Informe mensual 1' #carpeta donde se encuentran los archivos csv

# =========================
# Funciones
# =========================
def read_csv_inclinometro(path_file):
    """extract fecha from filename and read csv files in a given path

    Args:
        path_file (_type_): Path containing csv files

    Returns:
        _type_: _description_
    """
    csv_files = glob.glob(os.path.join(path_file, '*.csv'))
    if len(csv_files) == 0:
        print("No hay archivos CSV para leer data")
        return None, None
    # Get the filename (without path)
    filename = os.path.basename(csv_files[0])
    # Extract characters 25 to 34 (Python is 0-indexed, so we use [24:34])
    fecha_extracted = filename[24:34]
    return fecha_extracted ,csv_files

def corrige_csv(df):
    """Corrige las columnas del csv entregado por senseive

    Args:
        df (_type_): Dataframe com columnas corregidas
    """
    #guardas columnas como variable
    columnas=df.columns
    #elimina la ultima columna
    df = df.iloc[:, :-1]
    #agrega los indicies como columna
    df =df.reset_index()
    #renombra columnas en el orden correcto
    df.columns = columnas
    return df

# =========================
# Main (ejecución directa)
# =========================
if __name__ == "__main__":
    # Ejemplo de ejecución
    fecha_file, csvfile_dwnld = read_csv_inclinometro(path_files) #Nombre de archivo csv completo de data a leer
    if csvfile_dwnld is not None:
        for file in csvfile_dwnld:
            DATA = pd.read_csv(file, sep=',')
            DATA = corrige_csv(DATA)
