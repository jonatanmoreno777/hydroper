# -*- coding: utf-8 -*-
#!/usr/bin/env python
"""
Utilidades comunes para HydroPer
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
import warnings
import json
from datetime import datetime, timedelta

def validate_date_range(start_date: Optional[str], end_date: Optional[str]) -> tuple:
    """
    Validar y formatear fechas
    
    Parameters
    ----------
    start_date : str, optional
        Fecha de inicio
    end_date : str, optional
        Fecha de fin
        
    Returns
    -------
    tuple
        (start_date, end_date) formateadas
    """
    if start_date:
        try:
            start_date = pd.to_datetime(start_date).strftime('%Y-%m-%d')
        except:
            raise ValueError(f"Fecha de inicio inválida: {start_date}")
    
    if end_date:
        try:
            end_date = pd.to_datetime(end_date).strftime('%Y-%m-%d')
        except:
            raise ValueError(f"Fecha de fin inválida: {end_date}")
    
    return start_date, end_date

def calculate_completeness(data: pd.DataFrame) -> Dict[str, float]:
    """
    Calcular métricas de completitud
    
    Parameters
    ----------
    data : pd.DataFrame
        DataFrame con datos
        
    Returns
    -------
    Dict[str, float]
        Métricas de completitud
    """
    total_cells = data.size
    missing_cells = data.isna().sum().sum()
    complete_cells = total_cells - missing_cells
    
    return {
        'total_cells': total_cells,
        'missing_cells': missing_cells,
        'complete_cells': complete_cells,
        'completeness_percentage': (complete_cells / total_cells * 100) if total_cells > 0 else 0,
        'missing_percentage': (missing_cells / total_cells * 100) if total_cells > 0 else 0
    }

def format_station_name(name: str) -> str:
    """
    Formatear nombre de estación
    
    Parameters
    ----------
    name : str
        Nombre original
        
    Returns
    -------
    str
        Nombre formateado
    """
    # Eliminar caracteres especiales y espacios múltiples
    import re
    
    if not name:
        return "Sin nombre"
    
    # Eliminar tags HTML
    clean = re.sub(r'<[^>]+>', '', name)
    
    # Eliminar prefijos comunes
    clean = re.sub(r'^(Estación|Est\.|Station|ST|Stn)\s*', '', clean, flags=re.IGNORECASE)
    
    # Eliminar códigos numéricos largos
    clean = re.sub(r'\s+\d{5,}', '', clean)
    
    # Limpiar espacios
    clean = re.sub(r'\s+', ' ', clean).strip()
    
    # Capitalizar
    clean = clean.title()
    
    return clean

def export_to_excel(data_dict: Dict[str, pd.DataFrame], filename: str) -> None:
    """
    Exportar múltiples DataFrames a Excel
    
    Parameters
    ----------
    data_dict : Dict[str, pd.DataFrame]
        Diccionario con nombre y DataFrame
    filename : str
        Nombre del archivo Excel
    """
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        for sheet_name, df in data_dict.items():
            df.to_excel(writer, sheet_name=sheet_name[:31])  # Excel limita a 31 caracteres
    
    print(f"✅ Datos exportados a: {filename}")

def create_summary_report(stations: pd.DataFrame, data: pd.DataFrame, 
                         stats: Dict[str, Any]) -> pd.DataFrame:
    """
    Crear reporte resumen
    
    Parameters
    ----------
    stations : pd.DataFrame
        DataFrame de estaciones
    data : pd.DataFrame
        DataFrame de datos
    stats : Dict[str, Any]
        Estadísticas
        
    Returns
    -------
    pd.DataFrame
        Reporte resumen
    """
    summary = {
        'Fecha de generación': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
        'Número de estaciones': [len(stations)],
        'Número de registros': [len(data)],
        'Período cubierto': [f"{data.index.min().date()} - {data.index.max().date()}"],
        'Completitud inicial (%)': [stats.get('initial_completeness', 0)],
        'Completitud final (%)': [stats.get('final_completeness', 0)],
        'Huecos rellenados': [stats.get('filled_gaps', 0)],
        'Efectividad (%)': [stats.get('effectiveness', 0)],
        'Modelo utilizado': [stats.get('model_used', 'N/A')]
    }
    
    return pd.DataFrame(summary)

def check_package_dependencies() -> Dict[str, bool]:
    """
    Verificar dependencias de paquetes
    
    Returns
    -------
    Dict[str, bool]
        Estado de las dependencias
    """
    dependencies = {
        'pandas': False,
        'numpy': False,
        'requests': False,
        'plotly': False,
        'scikit-learn': False,
        'folium': False,
        'geopandas': False,
        'holoviews': False
    }
    
    for package in dependencies.keys():
        try:
            __import__(package)
            dependencies[package] = True
        except ImportError:
            pass
    
    return dependencies

def print_dependency_report() -> None:
    """
    Imprimir reporte de dependencias
    """
    deps = check_package_dependencies()
    
    print("📦 REPORTE DE DEPENDENCIAS")
    print("=" * 40)
    
    essential = ['pandas', 'numpy', 'requests', 'scikit-learn']
    optional = ['plotly', 'folium', 'geopandas', 'holoviews']
    
    print("\n⚡ ESENCIALES:")
    for dep in essential:
        status = "✅" if deps[dep] else "❌"
        print(f"  {status} {dep}")
    
    print("\n🎯 OPCIONALES:")
    for dep in optional:
        status = "✅" if deps[dep] else "❌"
        print(f"  {status} {dep}")
    
    missing_essential = [dep for dep in essential if not deps[dep]]
    if missing_essential:
        print(f"\n⚠️  Faltan dependencias esenciales: {', '.join(missing_essential)}")

def get_version() -> str:
    """
    Obtener versión de HydroPer
    
    Returns
    -------
    str
        Versión
    """
    return "1.0.0"

def help() -> None:
    """
    Mostrar ayuda de HydroPer
    """
    print("""
🌊 HydroPer - Librería para análisis hidrológico de Perú
======================================================

MÓDULOS DISPONIBLES:
-------------------
1. andrea.py      - Descarga de datos ANDREA
2. processing.py  - Procesamiento y análisis
3. plot.py        - Visualización de datos
4. complete.py    - Completado de datos faltantes
5. utils.py       - Utilidades comunes

EJEMPLOS DE USO:
---------------
# Descargar datos
from hydroper import get_data
datos = get_data(basin_name="Rímac", data_type="prec")

# Listar estaciones
from hydroper import list_stations
estaciones = list_stations(basin_name="Mantaro")

# Completar datos
from hydroper import complete_rf
datos_completos, stats = complete_rf("Acarí")

# Visualizar
from hydroper import Plot
fig = Plot.time_series_plotly(datos)

USO DESDE LÍNEA DE COMANDOS:
--------------------------
hydroper list --basin "Rímac"
hydroper download --basin "Mantaro" --type prec --output datos.csv
hydroper complete --basin "Acarí" --model all --output completados.csv
""")