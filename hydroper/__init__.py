# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 12:58:05 2025
@author: ASUS
"""

"""
HydroPer - Librería para análisis hidrológico de Perú
=====================================================

Una librería completa para descargar, procesar, analizar y visualizar
datos hidrológicos de la base de datos ANDREA de la ANA Perú.
"""

from .andrea import ANDREA, get_data, get_prec, get_flow, list_stations
from .processing import Processing, processing
from .plot import Plot

# Importar Preprocessing desde el archivo correcto
from .preprocessing import Preprocessing  # <- CON P MAYÚSCULA

from .complete import (
    complete_precipitation_universal,
    complete_rf,
    complete_xgboost,
    complete_catboost,
    complete_all_models,
    comparar_todos_modelos,
    procesar_cuenca
)

__version__ = "1.0.0"
__author__ = "HydroPer Team"
__all__ = [
    'ANDREA',
    'Processing',
    'processing',
    'Preprocessing',  # <- CON P MAYÚSCULA
    'Plot',
    'complete_precipitation_universal',
    'complete_rf',
    'complete_xgboost',
    'complete_catboost',
    'complete_all_models',
    'comparar_todos_modelos',
    'procesar_cuenca',
    'get_data',
    'get_prec',
    'get_flow',
    'list_stations'
]