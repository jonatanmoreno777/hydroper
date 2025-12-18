# -*- coding: utf-8 -*-
#!/usr/bin/env python
"""
HydroPer - Interfaz de línea de comandos
"""

import argparse
import sys
from typing import Optional
import pandas as pd

from .andrea import get_data, list_stations
from .processing import processing
from .plot import Plot
from .complete import (
    complete_precipitation_universal,
    complete_rf,
    complete_xgboost,
    complete_all_models,
    comparar_todos_modelos
)

def main():
    parser = argparse.ArgumentParser(
        description='HydroPer - Análisis hidrológico de Perú',
        epilog='Ejemplos:\n  hydroper list --basin "Rímac"\n  hydroper download --basin "Mantaro" --type prec\n  hydroper complete --basin "Acarí" --model all',
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Comandos disponibles')
    
    # Comando: list
    list_parser = subparsers.add_parser('list', help='Listar estaciones disponibles')
    list_parser.add_argument('--basin', type=str, help='Nombre de la cuenca')
    list_parser.add_argument('--type', type=str, choices=['both', 'prec', 'flow'], default='both',
                           help='Tipo de estaciones a listar')
    list_parser.add_argument('--output', type=str, help='Archivo de salida (CSV)')
    
    # Comando: download
    download_parser = subparsers.add_parser('download', help='Descargar datos')
    download_parser.add_argument('--basin', type=str, help='Nombre de la cuenca')
    download_parser.add_argument('--type', type=str, choices=['both', 'prec', 'flow'], default='both',
                               help='Tipo de datos a descargar')
    download_parser.add_argument('--start', type=str, help='Fecha de inicio (YYYY-MM-DD)')
    download_parser.add_argument('--end', type=str, help='Fecha de fin (YYYY-MM-DD)')
    download_parser.add_argument('--output', type=str, required=True, help='Archivo de salida (CSV)')
    
    # Comando: complete
    complete_parser = subparsers.add_parser('complete', help='Completar datos faltantes')
    complete_parser.add_argument('--basin', type=str, required=True, help='Nombre de la cuenca')
    complete_parser.add_argument('--model', type=str, 
                               choices=['rf', 'xgb', 'all', 'compare'], 
                               default='all',
                               help='Modelo a utilizar')
    complete_parser.add_argument('--start', type=str, help='Fecha de inicio (YYYY-MM-DD)')
    complete_parser.add_argument('--end', type=str, help='Fecha de fin (YYYY-MM-DD)')
    complete_parser.add_argument('--output', type=str, help='Archivo de salida (CSV)')
    
    # Comando: stats
    stats_parser = subparsers.add_parser('stats', help='Calcular estadísticas')
    stats_parser.add_argument('--input', type=str, required=True, help='Archivo de entrada (CSV)')
    stats_parser.add_argument('--type', type=str, choices=['prec', 'flow'], default='prec',
                            help='Tipo de datos')
    
    # Comando: plot
    plot_parser = subparsers.add_parser('plot', help='Generar gráficos')
    plot_parser.add_argument('--input', type=str, required=True, help='Archivo de entrada (CSV)')
    plot_parser.add_argument('--type', type=str, choices=['timeseries', 'monthly', 'fdc'], 
                           default='timeseries', help='Tipo de gráfico')
    plot_parser.add_argument('--output', type=str, help='Archivo de salida (HTML)')
    plot_parser.add_argument('--station', type=str, help='Nombre de la estación específica')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    try:
        if args.command == 'list':
            handle_list(args)
        elif args.command == 'download':
            handle_download(args)
        elif args.command == 'complete':
            handle_complete(args)
        elif args.command == 'stats':
            handle_stats(args)
        elif args.command == 'plot':
            handle_plot(args)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

def handle_list(args):
    """Manejar comando list"""
    print(f"🔍 Listando estaciones en la cuenca: {args.basin or 'Todas'}")
    
    stations = list_stations(
        station_type=args.type,
        basin_name=args.basin if args.basin else '',
        include_series_metadata=True
    )
    
    if stations.empty:
        print("❌ No se encontraron estaciones")
        return
    
    print(f"\n✅ Se encontraron {len(stations)} estaciones")
    print("\n📋 Primeras 10 estaciones:")
    print(stations.head(10).to_string())
    
    if args.output:
        stations.to_csv(args.output, index=False)
        print(f"📁 Lista guardada en: {args.output}")

def handle_download(args):
    """Manejar comando download"""
    print(f"📥 Descargando datos de la cuenca: {args.basin}")
    
    if not args.basin:
        print("❌ Se requiere especificar una cuenca con --basin")
        return
    
    data = get_data(
        basin_name=args.basin,
        data_type=args.type,
        start_date=args.start,
        end_date=args.end,
        threads=3
    )
    
    if data.empty:
        print("❌ No se pudieron descargar datos")
        return
    
    print(f"✅ Datos descargados: {data.shape[0]} registros, {data.shape[1]} estaciones")
    
    data.to_csv(args.output)
    print(f"📁 Datos guardados en: {args.output}")

def handle_complete(args):
    """Manejar comando complete"""
    if args.model == 'rf':
        data, stats = complete_rf(args.basin, args.start, args.end)
    elif args.model == 'xgb':
        data, stats = complete_xgboost(args.basin, args.start, args.end)
    elif args.model == 'all':
        data, stats = complete_all_models(args.basin, args.start, args.end)
    elif args.model == 'compare':
        resultados = comparar_todos_modelos(args.basin, args.start, args.end)
        if args.output:
            # Guardar resultados de comparación
            resultados_df = pd.DataFrame([
                {
                    'Modelo': modelo,
                    'Huecos_Llenados': info['huecos_llenados'],
                    'Efectividad': info['efectividad'],
                    'Completitud': info['completitud'],
                    'Estaciones': info['estaciones']
                }
                for modelo, info in resultados.items()
            ])
            resultados_df.to_csv(args.output, index=False)
            print(f"📁 Resultados de comparación guardados en: {args.output}")
        return
    
    if not data.empty and args.output:
        data.to_csv(args.output)
        print(f"📁 Datos completados guardados en: {args.output}")

def handle_stats(args):
    """Manejar comando stats"""
    print(f"📊 Calculando estadísticas para: {args.input}")
    
    data = pd.read_csv(args.input, index_col=0, parse_dates=True)
    
    stats = processing.compute_statistics(data, args.type)
    
    print("\n📈 ESTADÍSTICAS:")
    print(stats.to_string())
    
    # Guardar estadísticas
    stats_file = args.input.replace('.csv', '_stats.csv')
    stats.to_csv(stats_file)
    print(f"📁 Estadísticas guardadas en: {stats_file}")

def handle_plot(args):
    """Manejar comando plot"""
    print(f"📊 Generando gráfico: {args.type} para {args.input}")
    
    data = pd.read_csv(args.input, index_col=0, parse_dates=True)
    
    if args.type == 'timeseries':
        fig = Plot.time_series_plotly(
            data, 
            station_name=args.station,
            data_type='flow' if 'caudal' in args.input.lower() else 'prec'
        )
    elif args.type == 'monthly':
        fig = Plot.monthly_boxplot_plotly(
            data,
            data_type='flow' if 'caudal' in args.input.lower() else 'prec'
        )
    elif args.type == 'fdc':
        fig = Plot.fdc(data)
    
    if args.output:
        fig.write_html(args.output)
        print(f"📁 Gráfico guardado en: {args.output}")
    else:
        fig.show()

if __name__ == '__main__':
    main()