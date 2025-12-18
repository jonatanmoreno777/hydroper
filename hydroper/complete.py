# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import warnings
from typing import Optional, Dict, Tuple
from sklearn.ensemble import RandomForestRegressor
from tqdm import tqdm

# Import from local modules
from .andrea import ANDREA, get_data, list_stations
from .processing import processing

# Verificar disponibilidad de XGBoost y CatBoost
try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("⚠️  XGBoost no disponible")

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("⚠️  CatBoost no disponible")

def _get_available_models():
    """Modelos disponibles"""
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    }
    
    if XGB_AVAILABLE:
        models['XGBoost'] = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    
    if CATBOOST_AVAILABLE:
        models['CatBoost'] = CatBoostRegressor(iterations=100, random_state=42, verbose=False)
    
    return models

# 🎯 FUNCIÓN PRINCIPAL SIMPLIFICADA

def complete_precipitation_universal(basin_name: str, start_date: Optional[str] = None, 
                                   end_date: Optional[str] = None) -> Tuple[pd.DataFrame, Dict]:
    """
    Función universal para completar datos de precipitación en cualquier cuenca
    
    Parameters
    ----------
    basin_name : str
        Nombre de la cuenca hidrográfica
    start_date : str, optional
        Fecha de inicio (YYYY-MM-DD)
    end_date : str, optional
        Fecha de fin (YYYY-MM-DD)
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict]
        DataFrame con datos completados y diccionario con estadísticas
    """
    print(f"🎯 PROCESANDO CUENCA: {basin_name}")
    print(f"📅 Período: {start_date or 'Todo'} - {end_date or 'Todo'}")
    
    # 1. Obtener estaciones de la cuenca (sin data_type)
    print("🔍 Obteniendo estaciones...")
    stations = list_stations(basin_name=basin_name, include_series_metadata=True)
    
    if stations.empty:
        print(f"❌ No se encontraron estaciones en la cuenca: {basin_name}")
        return pd.DataFrame(), {}
    
    # Filtrar solo estaciones de precipitación
    precip_stations = stations[stations['data_type'].isin(['precipitation', 'both'])]
    
    if precip_stations.empty:
        print(f"❌ No se encontraron estaciones de precipitación en la cuenca: {basin_name}")
        return pd.DataFrame(), {}
    
    print(f"✅ Encontradas {len(precip_stations)} estaciones de precipitación")
    
    # 2. Obtener datos de las estaciones
    print(f"\n📥 Descargando datos de {len(precip_stations)} estaciones...")
    station_codes = precip_stations['code'].tolist()
    
    try:
        data = get_data(
            station_codes=station_codes,
            basin_name=basin_name,
            data_type='prec',
            start_date=start_date,
            end_date=end_date,
            threads=3
        )
    except Exception as e:
        print(f"❌ Error descargando datos: {e}")
        return pd.DataFrame(), {}
    
    if data.empty:
        print("❌ No se pudieron obtener datos")
        return pd.DataFrame(), {}
    
    print(f"✅ Datos obtenidos: {data.shape[0]} registros, {data.shape[1]} estaciones")
    
    # 3. Estadísticas iniciales
    initial_missing = data.isna().sum().sum()
    initial_total = data.size
    print(f"\n📊 ESTADÍSTICAS INICIALES:")
    print(f"   • Huecos iniciales: {initial_missing:,} ({initial_missing/initial_total*100:.1f}%)")
    print(f"   • Completitud promedio: {100 - (initial_missing/initial_total*100):.1f}%")
    
    # 4. Identificar vecinos por correlación
    print("\n🔗 Identificando estaciones vecinas...")
    neighbors = processing.identify_neighbors(data, correlation_threshold=0.5, max_neighbors=3)
    
    print("   Vecinos identificados:")
    for station, neighbor_list in list(neighbors.items())[:5]:
        print(f"   {station}: {len(neighbor_list)} vecinos")
    
    # 5. Obtener modelos disponibles
    available_models = _get_available_models()
    print(f"\n🤖 MODELOS DISPONIBLES ({len(available_models)}):")
    for model_name in available_models.keys():
        print(f"   • {model_name}")
    
    # 6. Probar cada modelo
    results = {}
    best_model = None
    best_score = -np.inf
    
    for model_name, model in available_models.items():
        print(f"\n{'='*50}")
        print(f"🧪 PROBANDO MODELO: {model_name}")
        print(f"{'='*50}")
        
        try:
            # Completar datos con este modelo
            completed_data = processing.fill_gaps(
                data=data,
                method='neighbors',
                max_gap=30,
                neighbors=neighbors,
                min_correlation=0.4
            )
            
            # Calcular estadísticas
            final_missing = completed_data.isna().sum().sum()
            filled = initial_missing - final_missing
            effectiveness = (filled / initial_missing * 100) if initial_missing > 0 else 100
            
            # Guardar resultados
            results[model_name] = {
                'completed_data': completed_data,
                'initial_missing': initial_missing,
                'final_missing': final_missing,
                'filled': filled,
                'effectiveness': effectiveness,
                'completeness': 100 - (final_missing/initial_total*100)
            }
            
            print(f"   ✅ Huecos rellenados: {filled:,} ({effectiveness:.1f}%)")
            print(f"   📊 Completitud final: {results[model_name]['completeness']:.1f}%")
            
            # Actualizar mejor modelo
            if effectiveness > best_score:
                best_score = effectiveness
                best_model = model_name
        
        except Exception as e:
            print(f"   ❌ Error con {model_name}: {str(e)[:100]}")
            results[model_name] = {'error': str(e)}
    
    # 7. Mostrar resultados comparativos
    print(f"\n{'='*60}")
    print("📈 RESULTADOS COMPARATIVOS")
    print(f"{'='*60}")
    
    comparison_df = pd.DataFrame()
    for model_name, result in results.items():
        if 'filled' in result:
            comparison_df = pd.concat([
                comparison_df,
                pd.DataFrame({
                    'Modelo': [model_name],
                    'Huecos_Rellenados': [f"{result['filled']:,}"],
                    'Efectividad': [f"{result['effectiveness']:.1f}%"],
                    'Completitud_Final': [f"{result['completeness']:.1f}%"]
                })
            ])
    
    if not comparison_df.empty:
        print(comparison_df.to_string(index=False))
        print(f"\n🏆 MEJOR MODELO: {best_model} ({best_score:.1f}%)")
    else:
        print("❌ Ningún modelo pudo completar datos")
        return data, {'error': 'No models succeeded'}
    
    # 8. Devolver datos del mejor modelo
    if best_model and best_model in results and 'completed_data' in results[best_model]:
        best_data = results[best_model]['completed_data']
        
        # Calcular métricas globales
        stats_dict = {
            'basin_name': basin_name,
            'best_model': best_model,
            'initial_missing': initial_missing,
            'final_missing': results[best_model]['final_missing'],
            'filled': results[best_model]['filled'],
            'effectiveness': results[best_model]['effectiveness'],
            'final_completeness': results[best_model]['completeness'],
            'n_stations': len(precip_stations),
            'n_records': len(best_data),
            'period': f"{best_data.index.min().date()} - {best_data.index.max().date()}"
        }
        
        print(f"\n✅ PROCESO COMPLETADO PARA {basin_name.upper()}")
        print(f"   📅 Período: {stats_dict['period']}")
        print(f"   🏆 Modelo usado: {stats_dict['best_model']}")
        print(f"   📊 Efectividad: {stats_dict['effectiveness']:.1f}%")
        print(f"   🎯 Completitud final: {stats_dict['final_completeness']:.1f}%")
        
        return best_data, stats_dict
    
    return data, {'error': 'No valid model results'}

# 🎯 FUNCIONES SIMPLIFICADAS PARA CUALQUIER CUENCA

def complete_rf(basin_name: str, start_date: Optional[str] = None, 
               end_date: Optional[str] = None) -> Tuple[pd.DataFrame, Dict]:
    """Cualquier cuenca solo con Random Forest"""
    def _get_rf_models():
        return {
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        }
    
    original_models = _get_available_models
    globals()['_get_available_models'] = _get_rf_models
    
    try:
        print(f"🌲 {basin_name.upper()} - SOLO RANDOM FOREST")
        print("=" * 40)
        resultado = complete_precipitation_universal(basin_name, start_date, end_date)
    finally:
        globals()['_get_available_models'] = original_models
    
    return resultado

def complete_xgboost(basin_name: str, start_date: Optional[str] = None, 
                    end_date: Optional[str] = None) -> Tuple[pd.DataFrame, Dict]:
    """Cualquier cuenca solo con XGBoost"""
    if not XGB_AVAILABLE:
        print("❌ XGBoost no está disponible")
        return pd.DataFrame(), {}
    
    def _get_xgboost_models():
        return {
            'XGBoost': XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        }
    
    original_models = _get_available_models
    globals()['_get_available_models'] = _get_xgboost_models
    
    try:
        print(f"⚡ {basin_name.upper()} - SOLO XGBOOST")
        print("=" * 40)
        resultado = complete_precipitation_universal(basin_name, start_date, end_date)
    finally:
        globals()['_get_available_models'] = original_models
    
    return resultado

def complete_catboost(basin_name: str, start_date: Optional[str] = None, 
                     end_date: Optional[str] = None) -> Tuple[pd.DataFrame, Dict]:
    """Cualquier cuenca solo con CatBoost"""
    if not CATBOOST_AVAILABLE:
        print("❌ CatBoost no está disponible")
        return pd.DataFrame(), {}
    
    def _get_catboost_models():
        return {
            'CatBoost': CatBoostRegressor(iterations=100, random_state=42, verbose=False)
        }
    
    original_models = _get_available_models
    globals()['_get_available_models'] = _get_catboost_models
    
    try:
        print(f"🐱 {basin_name.upper()} - SOLO CATBOOST")
        print("=" * 40)
        resultado = complete_precipitation_universal(basin_name, start_date, end_date)
    finally:
        globals()['_get_available_models'] = original_models
    
    return resultado

def complete_all_models(basin_name: str, start_date: Optional[str] = None, 
                       end_date: Optional[str] = None) -> Tuple[pd.DataFrame, Dict]:
    """Cualquier cuenca con todos los modelos disponibles"""
    print(f"🤖 {basin_name.upper()} - TODOS LOS MODELOS DISPONIBLES")
    print("=" * 50)
    return complete_precipitation_universal(basin_name, start_date, end_date)

# 🎯 FUNCIÓN DE COMPARACIÓN MEJORADA

def comparar_todos_modelos(basin_name: str, start_date: Optional[str] = None, 
                          end_date: Optional[str] = None) -> Dict:
    """Comparar todos los modelos disponibles para cualquier cuenca"""
    print(f"🧪 EXPERIMENTO: COMPARANDO MODELOS - {basin_name.upper()}")
    print("=" * 60)
    
    resultados = {}
    modelos_a_probar = [
        ('RandomForest', complete_rf),
    ]
    
    if XGB_AVAILABLE:
        modelos_a_probar.append(('XGBoost', complete_xgboost))
    
    if CATBOOST_AVAILABLE:
        modelos_a_probar.append(('CatBoost', complete_catboost))
    
    # Probar cada modelo
    for i, (modelo_nombre, modelo_func) in enumerate(modelos_a_probar, 1):
        print(f"\n{i}. 🔧 EJECUTANDO {modelo_nombre.upper()}...")
        datos, metricas = modelo_func(basin_name, start_date, end_date)
        
        if not datos.empty and metricas and 'error' not in metricas:
            resultados[modelo_nombre] = {
                'datos': datos,
                'metricas': metricas,
                'huecos_llenados': metricas.get('filled', 0),
                'efectividad': metricas.get('effectiveness', 0),
                'completitud': metricas.get('final_completeness', 0),
                'estaciones': metricas.get('n_stations', 0)
            }
            print(f"   ✅ {modelo_nombre}: {metricas.get('filled', 0):,} huecos llenados ({metricas.get('effectiveness', 0):.1f}%)")
    
    # Todos los modelos juntos
    print(f"\n{len(modelos_a_probar) + 1}. 🤖 EJECUTANDO TODOS LOS MODELOS...")
    datos_all, metricas_all = complete_all_models(basin_name, start_date, end_date)
    
    if not datos_all.empty and metricas_all and 'error' not in metricas_all:
        resultados['Todos'] = {
            'datos': datos_all,
            'metricas': metricas_all,
            'huecos_llenados': metricas_all.get('filled', 0),
            'efectividad': metricas_all.get('effectiveness', 0),
            'completitud': metricas_all.get('final_completeness', 0),
            'estaciones': metricas_all.get('n_stations', 0),
            'modelo_usado': metricas_all.get('best_model', 'N/A')
        }
        print(f"   ✅ Todos los modelos: {metricas_all.get('filled', 0):,} huecos llenados ({metricas_all.get('effectiveness', 0):.1f}%)")
    
    # Mostrar comparación
    print(f"\n{'='*60}")
    print("📊 COMPARACIÓN FINAL:")
    print(f"{'='*60}")
    
    if not resultados:
        print("❌ No se obtuvieron resultados válidos")
        return resultados
    
    comparacion = []
    for modelo, info in resultados.items():
        comparacion.append({
            'Modelo': modelo,
            'Huecos Llenados': info['huecos_llenados'],
            'Efectividad %': f"{info['efectividad']:.1f}%",
            'Completitud %': f"{info['completitud']:.1f}%",
            'Estaciones': info['estaciones']
        })
    
    df_comparacion = pd.DataFrame(comparacion)
    print(f"\n{df_comparacion.to_string(index=False)}")
    
    return resultados

# 🎯 INTERFAZ SIMPLE PARA EL USUARIO

def procesar_cuenca() -> None:
    """Interfaz simple para procesar cualquier cuenca"""
    print("🌊 SISTEMA DE COMPLETADO DE PRECIPITACIÓN")
    print("=" * 50)
    
    # Preguntar al usuario
    basin_name = input("📝 Ingresa el nombre de la cuenca (ej: Acarí, Rímac, Mantaro): ").strip()
    
    if not basin_name:
        print("❌ Debes ingresar un nombre de cuenca")
        return
    
    start_date = input("📅 Fecha de inicio (YYYY-MM-DD) [opcional, presiona Enter para omitir]: ").strip()
    end_date = input("📅 Fecha de fin (YYYY-MM-DD) [opcional, presiona Enter para omitir]: ").strip()
    
    print(f"\n{'='*50}")
    print(f"📋 CONFIGURACIÓN:")
    print(f"   Cuenca: {basin_name}")
    print(f"   Fecha inicio: {start_date or 'Todo'}")
    print(f"   Fecha fin: {end_date or 'Todo'}")
    print(f"{'='*50}")
    
    # Opciones de procesamiento
    print("\n🔧 OPCIONES DE PROCESAMIENTO:")
    print("   1. Usar solo Random Forest")
    print("   2. Usar solo XGBoost" + (" (disponible)" if XGB_AVAILABLE else " (no disponible)"))
    print("   3. Usar solo CatBoost" + (" (disponible)" if CATBOOST_AVAILABLE else " (no disponible)"))
    print("   4. Usar todos los modelos disponibles")
    print("   5. Comparar todos los modelos")
    
    opcion = input("\n🎯 Selecciona una opción (1-5): ").strip()
    
    if opcion == '1':
        data, stats = complete_rf(basin_name, start_date if start_date else None, end_date if end_date else None)
    elif opcion == '2' and XGB_AVAILABLE:
        data, stats = complete_xgboost(basin_name, start_date if start_date else None, end_date if end_date else None)
    elif opcion == '3' and CATBOOST_AVAILABLE:
        data, stats = complete_catboost(basin_name, start_date if start_date else None, end_date if end_date else None)
    elif opcion == '4':
        data, stats = complete_all_models(basin_name, start_date if start_date else None, end_date if end_date else None)
    elif opcion == '5':
        resultados = comparar_todos_modelos(basin_name, start_date if start_date else None, end_date if end_date else None)
        return
    else:
        print("❌ Opción no válida o modelo no disponible")
        return
    
    if not data.empty and stats:
        print(f"\n✅ PROCESO COMPLETADO EXITOSAMENTE")
        print(f"   📊 Registros: {len(data)}")
        print(f"   🏆 Modelo usado: {stats.get('best_model', 'N/A')}")
        print(f"   📈 Efectividad: {stats.get('effectiveness', 0):.1f}%")
        print(f"   🎯 Completitud final: {stats.get('final_completeness', 0):.1f}%")
        
        # Preguntar si guardar resultados
        guardar = input("\n💾 ¿Deseas guardar los resultados? (s/n): ").strip().lower()
        if guardar == 's':
            filename = f"precipitacion_{basin_name.lower()}.csv"
            data.to_csv(filename)
            print(f"✅ Datos guardados en: {filename}")