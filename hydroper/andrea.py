# -*- coding: utf-8 -*-
import requests
import pandas as pd
import numpy as np
import warnings
import json
import re
import time
from typing import Union, List, Optional, Dict
from multiprocessing.pool import ThreadPool
from threading import Lock
from tqdm import tqdm
from datetime import datetime, timedelta

class ANDREA:
    """
    Cliente para la base de datos ANDREA de la ANA Perú
    Con mapeo automático de nombres a códigos reales
    """
    
    BASE_URL = "https://snirh.ana.gob.pe/ANDREA"
    DEFAULT_TIMEOUT = 30
    MAX_THREADS = 5

    def __init__(self):
        self.session = requests.Session()
        self._setup_headers()
        self.lock = Lock()
        # Cache para mapeo de nombres a códigos
        self._name_to_code_cache = {}
        # Cache para estaciones por cuenca
        self._basin_stations_cache = {}
        # Cache para metadatos de series
        self._series_metadata_cache = {}
    
    def _setup_headers(self):
        self.session.headers.update({
            'Content-Type': 'application/json; charset=UTF-8',
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Referer': f'{self.BASE_URL}/Integrado.aspx',
            'Origin': self.BASE_URL,
            'X-RequestedWith': 'XMLHttpRequest'
        })

    @staticmethod
    def get_data(station_codes: Union[str, List[str], int, np.integer] = None,
                basin_name: str = None,
                data_type: str = 'both',
                start_date: Optional[str] = None,
                end_date: Optional[str] = None,
                threads: int = MAX_THREADS,
                source: str = 'ANDREAF') -> pd.DataFrame:
        """
        Obtiene datos de series temporales
        """
        andrea = ANDREA()
        
        # Determinar qué estaciones descargar
        station_codes_to_download = andrea._resolve_station_codes(station_codes, basin_name, data_type, source)
        
        if not station_codes_to_download:
            warnings.warn("No se encontraron estaciones para descargar")
            return pd.DataFrame()
        
        print(f"📥 Descargando {len(station_codes_to_download)} estaciones...")
        
        # 🔥 NUEVO: Convertir nombres a códigos reales
        real_codes = andrea._map_names_to_real_codes(station_codes_to_download)
        
        if not real_codes:
            warnings.warn("No se pudieron encontrar códigos reales para las estaciones")
            return pd.DataFrame()
            
        return andrea._fetch_data(real_codes, data_type, start_date, end_date, threads)

    def _map_names_to_real_codes(self, station_codes):
        """Convierte nombres/temp_codes a códigos reales de ANDREA"""
        real_codes = []
        
        for code in station_codes:
            # Convertir a string primero para manejar tanto int como str
            code_str = str(code)
            
            # Si ya es un código numérico real, usarlo directamente
            if code_str.isdigit() and len(code_str) <= 6:
                real_codes.append(code_str)
                continue
                
            # Si es un código temporal (TEMPXXXX) o nombre, buscar código real
            real_code = self._find_real_station_code(code_str)
            if real_code:
                real_codes.append(real_code)
                print(f"   🔍 Mapeo: '{code_str}' -> '{real_code}'")
            else:
                warnings.warn(f"No se pudo encontrar código real para: {code_str}")
        
        return real_codes

    def _find_real_station_code(self, station_identifier):
        """Busca el código real de una estación por nombre o código temporal"""
        # Verificar cache primero
        if station_identifier in self._name_to_code_cache:
            return self._name_to_code_cache[station_identifier]
        
        # Buscar en todas las cuencas
        cuencas = self._get_basins_from_api()
        
        for cuenca in cuencas:
            codigo_cuenca = cuenca.get('CodigoUH', '')
            estaciones = self._get_stations_from_api(codigo_cuenca)
            
            for estacion in estaciones:
                nombre_api = self._clean_name(estacion.get('NOM', ''))
                codigo_real = str(estacion.get('ID', ''))
                
                # Buscar por coincidencia de nombre
                if self._names_match(station_identifier, nombre_api):
                    self._name_to_code_cache[station_identifier] = codigo_real
                    return codigo_real
                
                # También buscar por código si es numérico
                if station_identifier.isdigit() and codigo_real == station_identifier:
                    self._name_to_code_cache[station_identifier] = codigo_real
                    return codigo_real
        
        # Si no se encuentra, devolver None
        return None

    def _names_match(self, name1, name2):
        """Verifica si dos nombres de estación coinciden"""
        if not name1 or not name2:
            return False
            
        clean1 = self._clean_name(str(name1)).lower()
        clean2 = self._clean_name(str(name2)).lower()
        
        if clean1 in clean2 or clean2 in clean1:
            return True
            
        words1 = set(clean1.split())
        words2 = set(clean2.split())
        common_words = words1.intersection(words2)
        
        significant_words = [w for w in common_words if len(w) > 3]
        return len(significant_words) >= 2

    def _clean_name(self, text):
        """Limpia nombre de estación"""
        if not text:
            return ""
        
        clean = re.sub(r'<[^>]+>', '', text)
        clean = re.sub(r'^(Estación|Est\.|Station|span|class|text|muted|medium)\s*', '', clean, flags=re.IGNORECASE)
        clean = re.sub(r'\s+\d{5,}', '', clean)
        clean = re.sub(r'[^\w\sáéíóúñÁÉÍÓÚÑ]', ' ', clean)
        clean = re.sub(r'\s+', ' ', clean).strip()
        
        return clean

    def _get_basins_from_api(self):
        """Obtiene cuencas desde la API"""
        url = f"{self.BASE_URL}/Integrado.aspx/EstacionBuscar"
        data = {"pCodigoUH": "", "pBuscar": "", "pTipo": "UH"}
        
        try:
            response = self.session.post(url, json=data, timeout=self.DEFAULT_TIMEOUT)
            if response.status_code == 200:
                result = response.json()
                if 'd' in result:
                    return json.loads(result['d'])
        except Exception as e:
            warnings.warn(f"Error obteniendo cuencas: {e}")
        
        return []

    def _get_stations_from_api(self, basin_code):
        """Obtiene estaciones de una cuenca desde API"""
        url = f"{self.BASE_URL}/Integrado.aspx/EstacionBuscar"
        data = {"pCodigoUH": basin_code, "pBuscar": "", "pTipo": "EST"}
        
        try:
            response = self.session.post(url, json=data, timeout=self.DEFAULT_TIMEOUT)
            if response.status_code == 200:
                result = response.json()
                if 'd' in result:
                    return json.loads(result['d'])
        except Exception as e:
            warnings.warn(f"Error obteniendo estaciones: {e}")
        
        return []

    def _get_station_details(self, station_id):
        """Obtiene detalles completos de una estación"""
        url = f"{self.BASE_URL}/index.aspx/EstacionSeleccionar"
        data = {"pIDEstacion": station_id}
        
        try:
            response = self.session.post(url, json=data, timeout=self.DEFAULT_TIMEOUT)
            if response.status_code == 200:
                result = response.json()
                if 'd' in result:
                    detalles = json.loads(result['d'])
                    if detalles and 'Lista' in detalles and len(detalles['Lista']) > 0:
                        estacion_data = detalles['Lista'][0]
                        return {
                            'OPERADOR': estacion_data.get('OPERADOR', ''),
                            'COOLONGITUD': estacion_data.get('COOLONGITUD', 0),
                            'COOLATITUD': estacion_data.get('COOLATITUD', 0),
                            'ALTITUD': estacion_data.get('ALTITUD', 0),
                            'NOMBRE': estacion_data.get('NOMBRE', ''),
                            'IDESTACION': estacion_data.get('IDESTACION', '')
                        }
        except Exception as e:
            warnings.warn(f"Error obteniendo detalles de estación {station_id}: {e}")
        
        return None

    def _get_station_operator_from_variables(self, station_id):
        """Obtiene el operador desde las variables de la estación"""
        variables = self._get_station_variables(station_id)
        if variables:
            for variable in variables:
                operador = variable.get('OPERADOR', '')
                if operador:
                    return operador
        return ''

    def _get_series_metadata_for_station(self, station_id, data_type):
        """Obtiene metadatos de la serie temporal para una estación"""
        cache_key = f"{station_id}_{data_type}"
        
        if cache_key in self._series_metadata_cache:
            return self._series_metadata_cache[cache_key]
        
        metadata = {
            'start_date': None,
            'end_date': None,
            'n_years': None,
            'total_count': 0,
            'complete_count': 0,
            'incomplete_count': 0,
            'completeness_%': 0,
            'missing_%': 0
        }
        
        try:
            variables = self._get_station_variables(station_id)
            if not variables:
                return metadata
            
            target_variable = None
            for var in variables:
                var_name = var.get('NOMBRE', '').upper()
                
                if data_type == 'precipitation':
                    if 'PRECIPITACION' in var_name or 'PRECIPITACIÓN' in var_name:
                        if "DIA" in var_name or "DIAR" in var_name:
                            target_variable = var
                            break
                elif data_type == 'flow':
                    if 'CAUDAL' in var_name:
                        if "DIA" in var_name or "DIAR" in var_name:
                            target_variable = var
                            break
            
            if not target_variable:
                return metadata
            
            full_data = self._download_full_series(station_id, target_variable)
            
            if full_data is not None and len(full_data) > 0:
                series = pd.Series(full_data)
                valid_series = series.dropna()
                
                if len(valid_series) > 0:
                    metadata['start_date'] = valid_series.index.min()
                    metadata['end_date'] = valid_series.index.max()
                    
                    if pd.notnull(metadata['start_date']) and pd.notnull(metadata['end_date']):
                        date_range = metadata['end_date'] - metadata['start_date']
                        metadata['n_years'] = round(date_range.days / 365.25, 1)
                    
                    date_range = pd.date_range(start=metadata['start_date'], 
                                              end=metadata['end_date'], 
                                              freq='D')
                    expected_total = len(date_range)
                    complete_count = len(valid_series)
                    incomplete_count = expected_total - complete_count
                    
                    metadata['total_count'] = expected_total
                    metadata['complete_count'] = complete_count
                    metadata['incomplete_count'] = incomplete_count
                    
                    if expected_total > 0:
                        completeness_pct = (complete_count / expected_total) * 100
                        missing_pct = (incomplete_count / expected_total) * 100
                        
                        metadata['completeness_%'] = round(completeness_pct, 2)
                        metadata['missing_%'] = round(missing_pct, 2)
            
        except Exception as e:
            print(f"   ⚠️  Error obteniendo metadatos para estación {station_id}: {str(e)[:100]}...")
        
        self._series_metadata_cache[cache_key] = metadata
        return metadata

    def _download_full_series(self, station_code, variable_info):
        """Descarga TODA la serie de datos"""
        url = f"{self.BASE_URL}/ServicioGeneral.asmx/SerieDatos"
        data = {
            "IDEstacion": station_code,
            "IDOperador": variable_info.get('IDOPERADOR', ''),
            "IDVariable": variable_info.get('ID', ''),
            "TipoSerie": "DIARIA",
            "pIDEstudio": variable_info.get('IDESTUDIO', ''),
            "IDUsuario": 0,
            "IDTipoRegistro": 1
        }
        
        try:
            response = self.session.post(url, json=data, timeout=60)
            if response.status_code == 200:
                result = response.json()
                if 'd' in result and result['d']:
                    return self._process_series_data(result['d'])
        except Exception as e:
            print(f"   ⚠️  Error descargando serie completa para {station_code}: {str(e)[:100]}...")
        
        return None

    def _resolve_station_codes(self, station_codes, basin_name, data_type, source):
        """Resuelve qué códigos de estación descargar"""
        codes_to_download = set()
        
        if station_codes is not None:
            if isinstance(station_codes, (str, int, np.integer)):
                codes_to_download.add(str(station_codes))
            elif hasattr(station_codes, '__len__'):
                codes_to_download.update(str(code) for code in station_codes)
        
        if basin_name is not None:
            basin_stations = self._get_stations_by_basin(basin_name, data_type, source)
            if not basin_stations.empty:
                basin_codes = basin_stations['code'].astype(str).tolist()
                codes_to_download.update(basin_codes)
                print(f"🏞️  Cuenca '{basin_name}': {len(basin_codes)} estaciones {data_type}")
        
        return list(codes_to_download)

    def _get_stations_by_basin(self, basin_name, data_type, source):
        """Obtiene estaciones de una cuenca desde la API"""
        cuencas = self._get_basins_from_api()
        cuenca_encontrada = None
        
        for cuenca in cuencas:
            nombre_cuenca = cuenca.get('NombreUH', '').lower()
            if basin_name.lower() in nombre_cuenca:
                cuenca_encontrada = cuenca
                break
        
        if not cuenca_encontrada:
            warnings.warn(f"No se encontró la cuenca: {basin_name}")
            return pd.DataFrame()
        
        codigo_cuenca = cuenca_encontrada.get('CodigoUH', '')
        estaciones = self._get_stations_from_api(codigo_cuenca)
        
        if not estaciones:
            return pd.DataFrame()
        
        estaciones_procesadas = []
        
        for estacion in estaciones:
            station_id = estacion.get('ID', '')
            
            detalles = self._get_station_details(station_id)
            operador = self._get_station_operator_from_variables(station_id)
            
            if detalles:
                variables = self._get_station_variables(station_id)
                tipo_estacion = self._determine_station_type(variables, data_type)
                
                if tipo_estacion:
                    series_metadata = self._get_series_metadata_for_station(station_id, tipo_estacion)
                    
                    estacion_info = {
                        'code': str(station_id),
                        'name': self._clean_name(estacion.get('NOM', '')),
                        'data_type': tipo_estacion,
                        'category': estacion.get('CAT', ''),
                        'basin': cuenca_encontrada.get('NombreUH', ''),
                        'operator': operador,
                        'latitude': detalles.get('COOLATITUD', 0),
                        'longitude': detalles.get('COOLONGITUD', 0),
                        'elevation': detalles.get('ALTITUD', 0),
                        'start_date': series_metadata['start_date'],
                        'end_date': series_metadata['end_date'],
                        'n_years': series_metadata['n_years'],
                        'total_count': series_metadata['total_count'],
                        'complete_count': series_metadata['complete_count'],
                        'incomplete_count': series_metadata['incomplete_count'],
                        'completeness_%': series_metadata['completeness_%'],
                        'missing_%': series_metadata['missing_%'],
                    }
                    estaciones_procesadas.append(estacion_info)
        
        return pd.DataFrame(estaciones_procesadas)

    def _determine_station_type(self, variables, requested_type):
        """Determina el tipo de estación basado en sus variables"""
        if not variables:
            return None
        
        has_precipitation = any(
            'PRECIPITACION' in v.get('NOMBRE', '').upper() or 
            'PRECIPITACIÓN' in v.get('NOMBRE', '').upper() 
            for v in variables
        )
        has_flow = any('CAUDAL' in v.get('NOMBRE', '').upper() for v in variables)
        
        if requested_type == 'both':
            if has_precipitation and has_flow:
                return 'both'
            elif has_precipitation:
                return 'precipitation'
            elif has_flow:
                return 'flow'
        elif requested_type == 'prec' and has_precipitation:
            return 'precipitation'
        elif requested_type == 'flow' and has_flow:
            return 'flow'
        
        return None

    @staticmethod
    def list_stations(station_type: str = 'both', 
                     basin_name: str = '', 
                     source: str = 'ANDREAF',
                     include_series_metadata: bool = True) -> pd.DataFrame:
        """Lista estaciones disponibles desde la API"""
        andrea = ANDREA()
        return andrea._get_stations_from_api_direct(station_type, basin_name, include_series_metadata)

    def _get_stations_from_api_direct(self, station_type: str, basin_name: str, include_series_metadata: bool = True) -> pd.DataFrame:
        """Obtiene estaciones directamente desde la API"""
        print("🔍 Obteniendo estaciones desde la API de ANDREA...")
        
        cuencas = self._get_basins_from_api()
        todas_estaciones = []
        
        if basin_name:
            cuencas_filtradas = [c for c in cuencas if basin_name.lower() in c.get('NombreUH', '').lower()]
            if not cuencas_filtradas:
                warnings.warn(f"No se encontró la cuenca: {basin_name}")
                return pd.DataFrame()
            cuencas = cuencas_filtradas
        
        print(f"📊 Procesando {len(cuencas)} cuencas...")
        print("📈 Esto puede tomar algunos minutos mientras se obtienen los metadatos de series...")
        
        for cuenca in tqdm(cuencas, desc="Procesando cuencas"):
            codigo_cuenca = cuenca.get('CodigoUH', '')
            nombre_cuenca = cuenca.get('NombreUH', '')
            
            estaciones = self._get_stations_from_api(codigo_cuenca)
            
            for estacion in estaciones:
                station_id = estacion.get('ID', '')
                
                detalles = self._get_station_details(station_id)
                variables = self._get_station_variables(station_id)
                operador = self._get_station_operator_from_variables(station_id)
                
                if detalles and variables:
                    tipo_estacion = self._determine_station_type(variables, station_type)
                    
                    if tipo_estacion:
                        series_metadata = {}
                        if include_series_metadata:
                            series_metadata = self._get_series_metadata_for_station(station_id, tipo_estacion)
                        else:
                            series_metadata = {
                                'start_date': None,
                                'end_date': None,
                                'n_years': None,
                                'total_count': 0,
                                'complete_count': 0,
                                'incomplete_count': 0,
                                'completeness_%': 0,
                                'missing_%': 0
                            }
                        
                        estacion_info = {
                            'code': str(station_id),
                            'name': self._clean_name(estacion.get('NOM', '')),
                            'data_type': tipo_estacion,
                            'category': estacion.get('CAT', ''),
                            'basin': nombre_cuenca,
                            'operator': operador,
                            'data_quality': 'Primario',
                            'latitude': detalles.get('COOLATITUD', 0),
                            'longitude': detalles.get('COOLONGITUD', 0),
                            'elevation': detalles.get('ALTITUD', 0),
                            'start_date': series_metadata['start_date'],
                            'end_date': series_metadata['end_date'],
                            'n_years': series_metadata['n_years'],
                            'total_count': series_metadata['total_count'],
                            'complete_count': series_metadata['complete_count'],
                            'incomplete_count': series_metadata['incomplete_count'],
                            'completeness_%': series_metadata['completeness_%'],
                            'missing_%': series_metadata['missing_%'],
                        }
                        todas_estaciones.append(estacion_info)
            
            time.sleep(0.2)
        
        if not todas_estaciones:
            return pd.DataFrame()
            
        df = pd.DataFrame(todas_estaciones)
        
        if station_type == 'prec':
            df = df[df['data_type'] == 'precipitation']
        elif station_type == 'flow':
            df = df[df['data_type'] == 'flow']
        
        column_order = [
            'code', 'name', 'data_type', 'category', 'basin', 
            'operator', 'data_quality', 'latitude', 'longitude', 'elevation',
            'start_date', 'end_date', 'n_years', 
            'total_count', 'complete_count', 'incomplete_count',
            'completeness_%', 'missing_%'
        ]
        available_cols = [col for col in column_order if col in df.columns]
        
        if 'start_date' in df.columns and 'end_date' in df.columns:
            df['start_date'] = df['start_date'].apply(lambda x: x.strftime('%Y-%m-%d') if pd.notnull(x) else 'N/A')
            df['end_date'] = df['end_date'].apply(lambda x: x.strftime('%Y-%m-%d') if pd.notnull(x) else 'N/A')
        
        print(f"\n✅ Se encontraron {len(df)} estaciones")
        if len(df) > 0 and 'completeness_%' in df.columns:
            avg_completeness = df['completeness_%'].mean()
            print(f"📊 Resumen de completitud:")
            print(f"   • Completitud promedio: {avg_completeness:.1f}%")
            print(f"   • Estaciones con datos: {(df['complete_count'] > 0).sum()}")
        
        return df[available_cols].reset_index(drop=True)

    def _fetch_data(self, station_codes, data_type, start_date, end_date, threads):
        """Descarga datos de las estaciones"""
        if len(station_codes) > 1:
            return self._fetch_parallel(station_codes, data_type, start_date, end_date, threads)
        else:
            return self._fetch_single_station(station_codes[0], data_type, start_date, end_date)

    def _fetch_parallel(self, station_codes, data_type, start_date, end_date, threads):
        """Descarga paralela de múltiples estaciones"""
        def process_station(station_code):
            try:
                return self._fetch_single_station(station_code, data_type, start_date, end_date)
            except Exception as e:
                warnings.warn(f"Error en estación {station_code}: {str(e)}")
                return pd.DataFrame()
        
        with ThreadPool(min(threads, len(station_codes))) as pool:
            results = list(tqdm(pool.imap(process_station, station_codes), 
                              total=len(station_codes),
                              desc="Descargando datos"))
        
        valid_results = [df for df in results if not df.empty]
        if valid_results:
            combined_df = pd.concat(valid_results, axis=1)
            return combined_df.sort_index()
        else:
            return pd.DataFrame()

    def _fetch_single_station(self, station_code, data_type, start_date, end_date):
        """Descarga datos de una sola estación"""
        variables = self._get_station_variables(station_code)
        if not variables:
            return pd.DataFrame()
        
        station_name = self._get_station_name(station_code)
        station_data = {}
        
        for variable in variables:
            var_name = variable.get('NOMBRE', '')
            var_upper = var_name.upper()
            
            if data_type == 'prec':
                if 'PRECIPITACION' not in var_upper and 'PRECIPITACIÓN' not in var_upper:
                    continue
            if data_type == 'flow' and 'CAUDAL' not in var_upper:
                continue
            
            if "DIA" in var_upper or "DIAR" in var_upper:
                daily_data = self._download_daily_series(station_code, variable)
                if daily_data is not None:
                    col_name = f"{station_name}_{var_name}" if station_name else f"{station_code}_{var_name}"
                    station_data[col_name] = daily_data
        
        if not station_data:
            return pd.DataFrame()
            
        df = pd.DataFrame(station_data)
        
        if start_date:
            start_date = pd.to_datetime(start_date)
            df = df[df.index >= start_date]
        if end_date:
            end_date = pd.to_datetime(end_date)
            df = df[df.index <= end_date]
            
        return df.sort_index()

    def _get_station_name(self, station_code):
        """Obtiene el nombre COMPLETO de una estación por su código"""
        if station_code in self._name_to_code_cache:
            return self._name_to_code_cache[station_code]
        
        cuencas = self._get_basins_from_api()
        
        for cuenca in cuencas:
            codigo_cuenca = cuenca.get('CodigoUH', '')
            estaciones = self._get_stations_from_api(codigo_cuenca)
            
            for estacion in estaciones:
                if str(estacion.get('ID', '')) == str(station_code):
                    nombre_completo = self._clean_name(estacion.get('NOM', ''))
                    self._name_to_code_cache[station_code] = nombre_completo
                    return nombre_completo
        
        return None

    def _get_station_variables(self, station_code):
        """Obtiene variables disponibles para una estación"""
        url = f"{self.BASE_URL}/index.aspx/VariableListarxEstacion"
        data = {"pIDEstacion": station_code, "pTipo": "DMA"}
        
        try:
            response = self.session.post(url, json=data, timeout=self.DEFAULT_TIMEOUT)
            if response.status_code == 200:
                result = response.json()
                if 'd' in result:
                    variables_data = json.loads(result['d'])
                    if isinstance(variables_data, list):
                        return variables_data
                    else:
                        return []
        except Exception as e:
            warnings.warn(f"Error obteniendo variables: {e}")
        
        return []

    def _download_daily_series(self, station_code, variable_info):
        """Descarga serie diaria de una variable"""
        url = f"{self.BASE_URL}/ServicioGeneral.asmx/SerieDatos"
        data = {
            "IDEstacion": station_code,
            "IDOperador": variable_info.get('IDOPERADOR', ''),
            "IDVariable": variable_info.get('ID', ''),
            "TipoSerie": "DIARIA",
            "pIDEstudio": variable_info.get('IDESTUDIO', ''),
            "IDUsuario": 0,
            "IDTipoRegistro": 1
        }
        
        try:
            response = self.session.post(url, json=data, timeout=60)
            if response.status_code == 200:
                result = response.json()
                if 'd' in result and result['d']:
                    return self._process_series_data(result['d'])
        except Exception as e:
            warnings.warn(f"Error descargando datos: {e}")
        
        return None

    def _process_series_data(self, raw_data):
        """Procesa datos de series temporales"""
        processed_data = []
        
        for item in raw_data:
            if isinstance(item, list) and len(item) >= 2:
                date_str, value = item[0], item[1]
                
                try:
                    date = pd.to_datetime(date_str)
                    
                    if value is None or value == '':
                        numeric_value = None
                    else:
                        if isinstance(value, str):
                            value = value.strip().replace(',', '.')
                        numeric_value = float(value)
                    
                    processed_data.append({'date': date, 'value': numeric_value})
                    
                except (ValueError, TypeError):
                    continue
        
        if not processed_data:
            return None
            
        df = pd.DataFrame(processed_data)
        return df.set_index('date')['value']

# Funciones de conveniencia
def get_data(station_codes=None, basin_name=None, data_type='both', 
             start_date=None, end_date=None, threads=5, source='ANDREAF'):
    return ANDREA.get_data(station_codes, basin_name, data_type, start_date, end_date, threads, source)

def get_prec(station_codes=None, basin_name=None, start_date=None, end_date=None, threads=5):
    return ANDREA.get_data(station_codes, basin_name, 'prec', start_date, end_date, threads)

def get_flow(station_codes=None, basin_name=None, start_date=None, end_date=None, threads=5):
    return ANDREA.get_data(station_codes, basin_name, 'flow', start_date, end_date, threads)

def list_stations(station_type='both', basin_name='', source='ANDREAF', include_series_metadata=True):
    return ANDREA.list_stations(station_type, basin_name, source, include_series_metadata)