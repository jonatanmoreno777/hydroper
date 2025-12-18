# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import warnings
from typing import Optional, Dict, List, Tuple
from tqdm import tqdm
from sklearn.ensemble import RandomForestRegressor

class Processing:
    """
    Clase para procesamiento y análisis de datos hidrológicos de ANDREA
    """
    
    @staticmethod
    def compute_statistics(data: pd.DataFrame, data_type: str = 'both') -> pd.DataFrame:
        """
        Compute comprehensive statistics for ANDREA time series.
        
        Parameters
        ----------
        data : pandas DataFrame
            Time series data with DatetimeIndex
        data_type : str, default 'both'
            Type of data: 'prec' for precipitation, 'flow' for flow, 'both' for both
            
        Returns
        -------
        pd.DataFrame
            DataFrame with statistics for each station
        """
        stats_list = []
        
        for column in data.columns:
            series = data[column].dropna()
            
            if series.empty:
                continue
                
            basic_stats = {
                'station': column,
                'data_type': data_type,
                'start_date': series.index.min(),
                'end_date': series.index.max(),
                'n_years': (series.index.max() - series.index.min()).days / 365.25,
                'total_count': len(series),
                'missing_count': data[column].isna().sum(),
                'missing_percentage': (data[column].isna().sum() / len(data)) * 100,
                'mean': series.mean(),
                'std': series.std(),
                'cv': series.std() / series.mean() if series.mean() != 0 else np.nan,
                'min': series.min(),
                'max': series.max(),
                'median': series.median(),
                'q25': series.quantile(0.25),
                'q75': series.quantile(0.75),
                'completeness': (1 - data[column].isna().mean()) * 100
            }
            
            if data_type == 'prec' or data_type == 'precipitation':
                basic_stats.update({
                    'zero_count': (series == 0).sum(),
                    'zero_percentage': ((series == 0).sum() / len(series)) * 100,
                    'rainy_days': (series > 0).sum(),
                    'rainy_percentage': ((series > 0).sum() / len(series)) * 100,
                })
            elif data_type == 'flow':
                basic_stats.update({
                    'zero_flow_days': (series == 0).sum(),
                    'zero_flow_percentage': ((series == 0).sum() / len(series)) * 100,
                })
            
            stats_list.append(basic_stats)
        
        return pd.DataFrame(stats_list)

    @staticmethod
    def identify_neighbors(
        data: pd.DataFrame,
        correlation_threshold: float = 0.7,
        max_neighbors: int = 3
    ) -> Dict[str, List[str]]:
        """
        Identifica estaciones vecinas basándose en correlación.
        
        Parameters
        ----------
        data : pandas DataFrame
            Time series data with multiple stations
        correlation_threshold : float, default 0.7
            Minimum correlation to consider stations as neighbors
        max_neighbors : int, default 3
            Maximum number of neighbors per station
            
        Returns
        -------
        Dict[str, List[str]]
            Dictionary with station names as keys and list of neighbor stations as values
        """
        neighbors = {}
        
        for station in data.columns:
            correlations = []
            for other_station in data.columns:
                if station != other_station:
                    # Calculate correlation between stations
                    combined = pd.concat([data[station], data[other_station]], axis=1).dropna()
                    if len(combined) > 30:  # Need enough overlapping data
                        corr = combined.iloc[:, 0].corr(combined.iloc[:, 1])
                        if not pd.isna(corr) and corr > correlation_threshold:
                            correlations.append((other_station, corr))
            
            # Sort by correlation (highest first)
            correlations.sort(key=lambda x: x[1], reverse=True)
            neighbors[station] = [station for station, _ in correlations[:max_neighbors]]
            
            if len(neighbors[station]) > 0:
                print(f"   {station}: {len(neighbors[station])} vecinos encontrados")
            else:
                print(f"   {station}: 0 vecinos encontrados")
        
        return neighbors

    @staticmethod
    def fill_gaps(
        data: pd.DataFrame,
        method: str = 'interpolation',
        max_gap: int = 30,
        neighbors: Optional[Dict[str, List[str]]] = None,
        seasonal_period: int = 365,
        min_correlation: float = 0.5
    ) -> pd.DataFrame:
        """
        Fill gaps in ANDREA data using various methods.
        
        Parameters
        ----------
        data : pandas DataFrame
            Time series data with gaps
        method : str, default 'interpolation'
            Method to use: 'interpolation', 'neighbors', 'climatology'
        max_gap : int, default 30
            Maximum gap length to fill
        neighbors : Dict[str, List[str]], optional
            Dictionary of station neighbors
        seasonal_period : int, default 365
            Seasonal period for climatological methods
        min_correlation : float, default 0.5
            Minimum correlation for neighbor-based methods
            
        Returns
        -------
        pd.DataFrame
            DataFrame with filled gaps
        """
        filled_data = data.copy()
        fill_report = {}
        
        for column in tqdm(filled_data.columns, desc=f"Rellenando huecos ({method})"):
            series = filled_data[column]
            gap_mask = series.isna()
            
            if not gap_mask.any():
                fill_report[column] = {'filled': 0, 'remaining': 0, 'effectiveness': 100}
                continue
            
            original_gaps = gap_mask.sum()
            
            if method == 'interpolation':
                # Linear interpolation
                filled_series = series.interpolate(
                    method='linear',
                    limit=max_gap,
                    limit_direction='both'
                )
                filled_data[column] = filled_series
                
            elif method == 'neighbors' and neighbors and column in neighbors:
                valid_neighbors = []
                neighbor_weights = []
                
                # Find valid neighbors with sufficient correlation
                for neighbor in neighbors[column]:
                    if neighbor in data.columns and neighbor != column:
                        # Calculate correlation with available data
                        combined = pd.concat([series, data[neighbor]], axis=1).dropna()
                        if len(combined) > 30:
                            corr = combined.iloc[:, 0].corr(combined.iloc[:, 1])
                            if not pd.isna(corr) and corr > min_correlation:
                                valid_neighbors.append(neighbor)
                                neighbor_weights.append(corr)
                
                if valid_neighbors:
                    # Use weighted average of neighbors
                    neighbor_df = data[valid_neighbors].copy()
                    
                    # Normalize weights
                    weights = np.array(neighbor_weights)
                    if weights.sum() > 0:
                        weights = weights / weights.sum()
                    
                    # Calculate weighted estimate for each gap
                    gap_indices = series[gap_mask].index
                    
                    for idx in gap_indices:
                        neighbor_values = []
                        neighbor_valid_weights = []
                        
                        for i, neighbor in enumerate(valid_neighbors):
                            neighbor_val = data[neighbor].loc[idx]
                            if not pd.isna(neighbor_val):
                                neighbor_values.append(neighbor_val)
                                neighbor_valid_weights.append(weights[i])
                        
                        if neighbor_values:
                            # Calculate weighted average
                            valid_weights = np.array(neighbor_valid_weights)
                            if valid_weights.sum() > 0:
                                valid_weights = valid_weights / valid_weights.sum()
                                weighted_avg = np.average(neighbor_values, weights=valid_weights)
                                filled_data.at[idx, column] = weighted_avg
                else:
                    warnings.warn(f"No hay estaciones vecinas válidas para {column}. Usando interpolación.")
                    filled_data[column] = series.interpolate(method='linear', limit=max_gap)
                    
            elif method == 'climatology':
                # Use daily climatology
                series_no_nan = series.dropna()
                
                if len(series_no_nan) > 0:
                    # Calculate daily mean
                    daily_mean = series_no_nan.groupby(series_no_nan.index.dayofyear).mean()
                    
                    # Fill gaps with climatology
                    def fill_with_climatology(s):
                        if pd.isna(s):
                            doy = s.name.dayofyear
                            return daily_mean.get(doy, np.nan)
                        return s
                    
                    filled_series = series.copy()
                    filled_series = filled_series.apply(fill_with_climatology)
                    filled_data[column] = filled_series
                else:
                    warnings.warn(f"No hay datos para calcular climatología para {column}.")
                    
            else:
                warnings.warn(f"Método {method} no reconocido. Usando interpolación.")
                filled_data[column] = series.interpolate(method='linear', limit=max_gap)
            
            # Calculate filling effectiveness
            final_gaps = filled_data[column].isna().sum()
            filled_gaps = original_gaps - final_gaps
            
            fill_report[column] = {
                'filled': filled_gaps,
                'remaining': final_gaps,
                'effectiveness': (filled_gaps / original_gaps * 100) if original_gaps > 0 else 100
            }
        
        # Print summary report
        original_total_gaps = data.isna().sum().sum()
        final_total_gaps = filled_data.isna().sum().sum()
        filled_total_gaps = original_total_gaps - final_total_gaps
        
        print("\n" + "="*60)
        print("📊 REPORTE DE RELLENO DE HUECOS")
        print("="*60)
        print(f"Método utilizado: {method}")
        print(f"\nESTADÍSTICAS GLOBALES:")
        print(f"   • Huecos originales totales: {original_total_gaps:,}")
        print(f"   • Huecos rellenados: {filled_total_gaps:,}")
        print(f"   • Huecos restantes: {final_total_gaps:,}")
        print(f"   • Efectividad global: {(filled_total_gaps/original_total_gaps*100):.1f}%" if original_total_gaps > 0 else "100%")
        
        # Print top 5 stations with best filling
        if fill_report:
            effectiveness_list = []
            for station, report in fill_report.items():
                if 'effectiveness' in report:
                    effectiveness_list.append((station, report['effectiveness']))
            
            if effectiveness_list:
                effectiveness_list.sort(key=lambda x: x[1], reverse=True)
                print(f"\n🏆 TOP 5 ESTACIONES CON MEJOR RELLENO:")
                for station, eff in effectiveness_list[:5]:
                    print(f"   • {station}: {eff:.1f}% efectividad")
        
        print("="*60)
        
        return filled_data

    @staticmethod
    def calculate_correlations(data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate correlation matrix between stations.
        
        Parameters
        ----------
        data : pandas DataFrame
            Time series data
            
        Returns
        -------
        pd.DataFrame
            Correlation matrix
        """
        # Drop columns with too many missing values
        valid_columns = []
        for col in data.columns:
            if data[col].count() > len(data) * 0.1:  # At least 10% data
                valid_columns.append(col)
        
        if len(valid_columns) < 2:
            warnings.warn("No hay suficientes datos para calcular correlaciones")
            return pd.DataFrame()
        
        valid_data = data[valid_columns]
        
        # Calculate correlation matrix
        corr_matrix = valid_data.corr()
        
        return corr_matrix

    @staticmethod
    def detect_outliers(
        data: pd.DataFrame,
        method: str = 'iqr',
        threshold: float = 3.0
    ) -> pd.DataFrame:
        """
        Detect outliers in time series data.
        
        Parameters
        ----------
        data : pandas DataFrame
            Time series data
        method : str, default 'iqr'
            Method to detect outliers: 'iqr' or 'zscore'
        threshold : float, default 3.0
            Threshold for outlier detection
            
        Returns
        -------
        pd.DataFrame
            Boolean mask of outliers
        """
        outliers = pd.DataFrame(index=data.index, columns=data.columns)
        
        for column in data.columns:
            series = data[column].dropna()
            
            if len(series) == 0:
                outliers[column] = False
                continue
            
            if method == 'iqr':
                # IQR method
                Q1 = series.quantile(0.25)
                Q3 = series.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                # Identify outliers
                column_outliers = (series < lower_bound) | (series > upper_bound)
                
            elif method == 'zscore':
                # Z-score method
                mean = series.mean()
                std = series.std()
                
                if std > 0:
                    z_scores = np.abs((series - mean) / std)
                    column_outliers = z_scores > threshold
                else:
                    column_outliers = pd.Series(False, index=series.index)
            
            else:
                warnings.warn(f"Método {method} no reconocido. Usando IQR.")
                Q1 = series.quantile(0.25)
                Q3 = series.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                column_outliers = (series < lower_bound) | (series > upper_bound)
            
            # Map back to original index
            outliers[column] = data[column].map(lambda x: True if pd.isna(x) else False)
            outliers.loc[series.index, column] = column_outliers
        
        return outliers

    @staticmethod
    def aggregate_temporal(
        data: pd.DataFrame,
        frequency: str = 'M',
        agg_func: str = 'mean'
    ) -> pd.DataFrame:
        """
        Aggregate time series data to different temporal resolutions.
        
        Parameters
        ----------
        data : pandas DataFrame
            Daily time series data
        frequency : str, default 'M'
            Frequency for aggregation: 'D' (daily), 'W' (weekly), 'M' (monthly), 'Y' (yearly)
        agg_func : str, default 'mean'
            Aggregation function: 'mean', 'sum', 'max', 'min', 'median'
            
        Returns
        -------
        pd.DataFrame
            Aggregated data
        """
        # Map frequency strings to pandas offset aliases
        freq_map = {
            'D': 'D',
            'daily': 'D',
            'W': 'W',
            'weekly': 'W',
            'M': 'MS',  # Month start
            'monthly': 'MS',
            'Y': 'YS',  # Year start
            'yearly': 'YS'
        }
        
        if frequency not in freq_map:
            raise ValueError(f"Frecuencia no válida: {frequency}. Use 'D', 'W', 'M', o 'Y'.")
        
        # Map aggregation function
        agg_map = {
            'mean': np.mean,
            'sum': np.sum,
            'max': np.max,
            'min': np.min,
            'median': np.median
        }
        
        if agg_func not in agg_map:
            raise ValueError(f"Función de agregación no válida: {agg_func}.")
        
        # Resample data
        resampled = data.resample(freq_map[frequency]).apply(agg_map[agg_func])
        
        return resampled

# Crear instancia global para uso fácil
processing = Processing()