# -*- coding: utf-8 -*-
"""
Módulo de visualización para HydroPer
Compatibilidad completa con o sin bibliotecas opcionales
"""

import numpy as np
import pandas as pd
import plotly.figure_factory as ff
import plotly.graph_objects as go
import plotly.express as px
from math import ceil, log
from typing import List, Optional, Dict, Union, Any

# ========== IMPORTACIONES CONDICIONALES ==========

# Folium (opcional)
try:
    import folium
    import geopandas as gpd
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False
    folium = None
    gpd = None

# HoloViews (opcional) - Solución robusta
class _HvDummy:
    """Clase dummy para cuando HoloViews no está instalado"""
    class Curve:
        def opts(self, **kwargs):
            return self
    class Overlay:
        def opts(self, **kwargs):
            return self
    class BoxWhisker:
        def opts(self, **kwargs):
            return self
    
    @staticmethod
    def save(*args, **kwargs):
        raise ImportError("HoloViews no está instalado")
    
    @staticmethod
    def extension(x):
        return None

# Intentar importar HoloViews
try:
    import holoviews as hv
    from holoviews import opts
    hv.extension('bokeh')
    HOLOVIEWS_AVAILABLE = True
except ImportError:
    HOLOVIEWS_AVAILABLE = False
    hv = _HvDummy()

# ========== CLASE PRINCIPAL ==========

class Plot:
    """
    Clase para visualización de datos hidrológicos
    Funciona con o sin bibliotecas opcionales instaladas
    """
    
    # ========== MÉTODOS BÁSICOS (SIEMPRE DISPONIBLES) ==========
    
    @staticmethod
    def fdc(data: pd.DataFrame, y_log_scale: bool = True) -> go.Figure:
        """
        Curva de duración de caudal
        
        Parameters
        ----------
        data : pandas DataFrame
            Datos diarios con DatetimeIndex, cada columna es una estación
        y_log_scale : bool, default True
            Si True, el eje Y usa escala logarítmica
            
        Returns
        -------
        plotly.graph_objects.Figure
        """
        fig = go.Figure()
        y_max = 0
        
        for name in data.columns:
            series = data[name].dropna()
            if len(series) == 0:
                continue
                
            n = len(series)
            y = np.sort(series)
            y = y[::-1]  # Orden descendente
            y_max = max(y_max, y.max())
            x = (np.arange(1, n + 1) / n) * 100
            
            fig.add_trace(go.Scatter(
                x=x, 
                y=y, 
                mode='lines', 
                name=name,
                line=dict(width=2)
            ))
        
        if y_log_scale and y_max > 0:
            ticks = 10 ** np.arange(1, ceil(log(y_max, 10)) + 1, 1)
            fig.update_layout(
                yaxis=dict(
                    tickmode='array', 
                    tickvals=ticks, 
                    dtick=2
                ), 
                yaxis_type="log"
            )
        
        fig.update_layout(
            xaxis=dict(tickmode='array', tickvals=np.arange(0, 101, 10)),
            title="Curva de Duración de Caudal",
            xaxis_title="Porcentaje de tiempo igualado o excedido (%)",
            yaxis_title="Caudal (m³/s)",
            height=500,
            template='plotly_white'
        )
        
        return fig
    
    @staticmethod
    def gantt(data: pd.DataFrame, monthly: bool = True) -> go.Figure:
        """
        Diagrama de Gantt para disponibilidad temporal de datos
        
        Parameters
        ----------
        data : pandas DataFrame
            Datos diarios con DatetimeIndex
        monthly : bool, default True
            Si True, agrupa por meses
            
        Returns
        -------
        plotly.graph_objects.Figure
        """
        date_index = pd.date_range(data.index[0], data.index[-1], freq='D')
        data = data.reindex(date_index)
        periods = []
        
        for column in data.columns:
            series = data[column]
            
            if monthly:
                # Agrupar por meses
                missing = series.isnull().groupby(pd.Grouper(freq='1MS')).sum().to_frame()
                series_drop = missing.loc[missing[column] < 7]  # Mes con menos de 7 datos faltantes
                DELTA = 'M'
            else:
                series_drop = series.dropna()
                DELTA = 'D'
            
            if series_drop.shape[0] > 1:
                task = column
                resource = 'Datos disponibles'
                
                # Procesar periodos continuos
                start = str(series_drop.index[0].year) + '-' + str(series_drop.index[0].month).zfill(2) + '-' + str(series_drop.index[0].day).zfill(2)
                finish = 0
                
                for i in range(len(series_drop)):
                    if i != 0 and round((series_drop.index[i] - series_drop.index[i - 1]) / np.timedelta64(1, DELTA), 0) != 1:
                        finish = str(series_drop.index[i - 1].year) + '-' + str(series_drop.index[i - 1].month).zfill(2) + '-' + str(series_drop.index[i - 1].day).zfill(2)
                        periods.append(dict(Task=task, Start=start, Finish=finish, Resource=resource))
                        start = str(series_drop.index[i].year) + '-' + str(series_drop.index[i].month).zfill(2) + '-' + str(series_drop.index[i].day).zfill(2)
                        finish = 0
                
                finish = str(series_drop.index[-1].year) + '-' + str(series_drop.index[-1].month).zfill(2) + '-' + str(series_drop.index[-1].day).zfill(2)
                periods.append(dict(Task=task, Start=start, Finish=finish, Resource=resource))
        
        if not periods:
            # Crear figura vacía
            fig = go.Figure()
            fig.update_layout(
                title="Diagrama de Gantt - Sin datos continuos",
                xaxis_title="Fecha",
                yaxis_title="Estación",
                height=400
            )
            return fig
        
        periods_df = pd.DataFrame(periods)
        start_year = periods_df['Start'].apply(lambda x: int(x[:4])).min()
        finish_year = periods_df['Start'].apply(lambda x: int(x[:4])).max()
        
        colors = {'Datos disponibles': 'rgb(0, 191, 255)'}
        
        fig = ff.create_gantt(
            periods_df, 
            colors=colors, 
            index_col='Resource', 
            show_colorbar=True,
            showgrid_x=True,
            showgrid_y=True,
            group_tasks=True,
            title='Disponibilidad Temporal de Datos'
        )
        
        fig.layout.xaxis.tickvals = pd.date_range(
            '1/1/' + str(start_year), 
            '12/31/' + str(finish_year + 1), 
            freq='2AS'
        )
        fig.layout.xaxis.ticktext = pd.date_range(
            '1/1/' + str(start_year), 
            '12/31/' + str(finish_year + 1), 
            freq='2AS'
        ).year
        
        fig.update_layout(height=300 + len(data.columns) * 30)
        
        return fig
    
    @staticmethod
    def time_series(data: pd.DataFrame, 
                   station_name: Optional[str] = None,
                   data_type: str = 'flow',
                   title: Optional[str] = None) -> go.Figure:
        """
        Serie temporal interactiva
        
        Parameters
        ----------
        data : pandas DataFrame
            Datos de series temporales
        station_name : str, optional
            Nombre específico de estación a graficar
        data_type : str, default 'flow'
            Tipo de datos: 'flow' o 'prec'
        title : str, optional
            Título personalizado
            
        Returns
        -------
        plotly.graph_objects.Figure
        """
        fig = go.Figure()
        
        # Seleccionar datos a graficar
        if station_name and station_name in data.columns:
            plot_data = data[[station_name]]
            station_display = station_name.split('_', 1)[1] if '_' in station_name else station_name
        else:
            plot_data = data
            station_display = "Múltiples estaciones"
        
        # Configurar etiquetas de ejes
        ylabel = 'Caudal [m³/s]' if data_type == 'flow' else 'Precipitación [mm]'
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        for i, column in enumerate(plot_data.columns):
            series = plot_data[column].dropna()
            if len(series) == 0:
                continue
                
            display_name = column.split('_', 1)[1] if '_' in column else column
            
            fig.add_trace(go.Scatter(
                x=series.index,
                y=series.values,
                mode='lines',
                name=display_name,
                line=dict(width=2, color=colors[i % len(colors)]),
                hovertemplate='<b>%{x}</b><br>Valor: %{y:.2f}<extra></extra>'
            ))
        
        # Configurar título
        if title is None:
            title = f'{station_display} - Serie Temporal de {data_type}'
        
        fig.update_layout(
            title=title,
            xaxis_title='Fecha',
            yaxis_title=ylabel,
            hovermode='x unified',
            height=500,
            showlegend=True,
            template='plotly_white'
        )
        
        return fig
    
    @staticmethod
    def monthly_boxplot(data: pd.DataFrame, 
                       data_type: str = 'flow',
                       title: Optional[str] = None) -> go.Figure:
        """
        Boxplot mensual de distribución
        
        Parameters
        ----------
        data : pandas DataFrame
            Datos diarios
        data_type : str, default 'flow'
            Tipo de datos: 'flow' o 'prec'
        title : str, optional
            Título personalizado
            
        Returns
        -------
        plotly.graph_objects.Figure
        """
        # Preparar datos
        plot_data = []
        month_names = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                      'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        
        for column in data.columns:
            series = data[column].dropna()
            for date, value in series.items():
                plot_data.append({
                    'Mes': month_names[date.month - 1],
                    'Valor': value,
                    'Estación': column.split('_', 1)[1] if '_' in column else column
                })
        
        if not plot_data:
            # Crear figura vacía
            fig = go.Figure()
            fig.update_layout(
                title="Boxplot Mensual - Sin datos",
                height=400
            )
            return fig
        
        df_plot = pd.DataFrame(plot_data)
        
        # Crear figura
        fig = go.Figure()
        
        for mes in month_names:
            mes_data = df_plot[df_plot['Mes'] == mes]['Valor']
            if len(mes_data) > 0:
                fig.add_trace(go.Box(
                    y=mes_data,
                    name=mes,
                    boxpoints=False,
                    marker_color='lightblue',
                    line=dict(color='darkblue')
                ))
        
        # Configurar
        ylabel = 'Caudal [m³/s]' if data_type == 'flow' else 'Precipitación [mm]'
        
        if title is None:
            title = f'Distribución Mensual de {data_type}'
        
        fig.update_layout(
            title=title,
            xaxis_title='Mes',
            yaxis_title=ylabel,
            height=500,
            template='plotly_white',
            showlegend=False
        )
        
        return fig
    
    @staticmethod
    def comparison_plotly(data_dict: Dict[str, pd.DataFrame], 
                         data_type: str = 'flow',
                         title: Optional[str] = None) -> go.Figure:
        """
        Comparación de múltiples series temporales
        
        Parameters
        ----------
        data_dict : dict
            Diccionario {etiqueta: dataframe}
        data_type : str, default 'flow'
            Tipo de datos: 'flow' o 'prec'
        title : str, optional
            Título personalizado
            
        Returns
        -------
        plotly.graph_objects.Figure
        """
        fig = go.Figure()
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
        for i, (label, df) in enumerate(data_dict.items()):
            if len(df.columns) == 0:
                continue
                
            # Usar primera columna para comparación
            series = df[df.columns[0]].dropna()
            if len(series) == 0:
                continue
            
            fig.add_trace(go.Scatter(
                x=series.index,
                y=series.values,
                mode='lines',
                name=label,
                line=dict(width=2, color=colors[i % len(colors)]),
                hovertemplate=f'<b>{label}</b><br>Fecha: %{{x}}<br>Valor: %{{y:.2f}}<extra></extra>'
            ))
        
        ylabel = 'Caudal [m³/s]' if data_type == 'flow' else 'Precipitación [mm]'
        
        if title is None:
            title = f'Comparación de {data_type}'
        
        fig.update_layout(
            title=title,
            xaxis_title='Fecha',
            yaxis_title=ylabel,
            hovermode='x unified',
            height=500,
            template='plotly_white'
        )
        
        return fig
    
    # ========== MÉTODOS CON FOLIUM ==========
    
    @staticmethod
    def spatial_stations_folium(stations: pd.DataFrame,
                               basins_shp_path: str = "https://raw.githubusercontent.com/jonatanmoreno777/Create-App/main/Shp/UH.shp"):
        """
        Mapa interactivo con capas satelitales
        
        Parameters
        ----------
        stations : pandas DataFrame
            DataFrame con información de estaciones
        basins_shp_path : str, optional
            URL o ruta al shapefile de cuencas
            
        Returns
        -------
        Union[folium.Map, str]
            Mapa interactivo o mensaje de error
        """
        if not FOLIUM_AVAILABLE:
            return "Folium no está instalado. Ejecuta: pip install folium geopandas"
        
        try:
            # Filtrar estaciones válidas
            valid_stations = stations.dropna(subset=['latitude', 'longitude']).copy()
            
            if len(valid_stations) == 0:
                return "No hay estaciones con coordenadas válidas"
            
            # Crear mapa centrado en Perú
            mapa = folium.Map(
                location=[-9.1900, -75.0152],
                zoom_start=5,
                tiles='OpenStreetMap'
            )
            
            # ========== CAPAS DE MAPA ==========
            
            # Google Satellite
            folium.TileLayer(
                tiles='https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}',
                attr='Google Satellite',
                name='Google Satélite'
            ).add_to(mapa)
            
            # ESRI Satellite
            folium.TileLayer(
                tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                attr='ESRI Satellite',
                name='ESRI Satélite'
            ).add_to(mapa)
            
            # Otras capas
            folium.TileLayer('OpenStreetMap', name='OpenStreetMap').add_to(mapa)
            folium.TileLayer('Stamen Terrain', name='Stamen Terrain').add_to(mapa)
            folium.TileLayer('CartoDB positron', name='CartoDB Positron').add_to(mapa)
            
            # ========== CAPA DE CUENCAS ==========
            if basins_shp_path:
                try:
                    cuencas_gdf = gpd.read_file(basins_shp_path)
                    
                    folium.GeoJson(
                        cuencas_gdf,
                        name='Unidades Hidrográficas',
                        style_function=lambda x: {
                            'fillColor': 'lightblue',
                            'color': 'darkblue',
                            'weight': 1,
                            'fillOpacity': 0.2
                        },
                        tooltip=folium.GeoJsonTooltip(
                            fields=['NOMBRE', 'CODIGO', 'NOMB_UH_N1', 'NOMB_UH_N2', 'AREA_KM2'],
                            aliases=['Cuenca:', 'Código:', 'Nivel 1:', 'Nivel 2:', 'Área (km²):'],
                        )
                    ).add_to(mapa)
                except Exception as e:
                    print(f"⚠️ No se pudo cargar shapefile: {str(e)[:80]}")
            
            # ========== MARCADORES ==========
            color_mapping = {
                'precipitation': 'blue',
                'flow': 'green',
                'both': 'purple'
            }
            
            for idx, row in valid_stations.iterrows():
                data_type = str(row.get('data_type', '')).lower()
                color = color_mapping.get(data_type, 'red')
                
                popup_text = f"""
                <div style="min-width: 250px;">
                    <h4 style="margin: 0 0 8px 0;">🏪 {row.get('name', 'N/A')}</h4>
                    <hr>
                    <b>Código:</b> {row.get('code', 'N/A')}<br>
                    <b>Tipo:</b> {row.get('data_type', 'N/A')}<br>
                    <b>Cuenca:</b> {row.get('basin', 'N/A')}<br>
                    <b>Elevación:</b> {row.get('elevation', 'N/A')} m<br>
                    <b>Latitud:</b> {row['latitude']:.3f}<br>
                    <b>Longitud:</b> {row['longitude']:.3f}
                </div>
                """
                
                folium.Marker(
                    location=[row['latitude'], row['longitude']],
                    popup=folium.Popup(popup_text, max_width=300),
                    tooltip=row.get('name', 'Estación'),
                    icon=folium.Icon(color=color, icon='info-sign')
                ).add_to(mapa)
            
            # ========== CONTROLES ==========
            folium.LayerControl().add_to(mapa)
            
            # Título
            title_html = '''
            <h3 align="center" style="font-size:18px; margin:10px;">
                <b>🗺️ Estaciones ANDREA - Vista Satelital</b>
            </h3>
            '''
            mapa.get_root().html.add_child(folium.Element(title_html))
            
            return mapa
            
        except Exception as e:
            return f"Error creando mapa: {str(e)[:100]}"
    
    # ========== MÉTODOS CON HOLOVIEWS ==========
    
    @staticmethod
    def hydro_ts(data: pd.DataFrame, station_name: Optional[str] = None, 
                data_type: str = 'flow', title: Optional[str] = None, **kwargs):
        """
        Serie temporal interactiva con HoloViews
        
        Parameters
        ----------
        data : pandas DataFrame
            Datos de series temporales
        station_name : str, optional
            Estación específica a graficar
        data_type : str, default 'flow'
            Tipo de datos: 'flow' o 'prec'
        title : str, optional
            Título personalizado
        **kwargs : opciones de estilo adicionales
            
        Returns
        -------
        Union[hv.Curve, str]
            Gráfico HoloViews o mensaje de error
        """
        if not HOLOVIEWS_AVAILABLE:
            return "HoloViews no está instalado. Ejecuta: pip install holoviews bokeh"
        
        # Seleccionar datos
        if station_name and station_name in data.columns:
            plot_data = data[[station_name]].copy()
            station_display = station_name.split('_', 1)[1] if '_' in station_name else station_name
        else:
            plot_data = data.copy()
            station_display = "Múltiples estaciones"
        
        # Configuración por defecto
        defaults = {
            'flow': {
                'ylabel': 'Caudal [m³/s]',
                'color': 'navy',
                'line_width': 2,
                'height': 400,
                'width': 800
            },
            'prec': {
                'ylabel': 'Precipitación [mm]',
                'color': 'steelblue', 
                'line_width': 1,
                'height': 400,
                'width': 800
            }
        }
        
        config = defaults.get(data_type, defaults['flow'])
        config.update(kwargs)
        
        # Crear curvas
        curves = []
        colors = ['navy', 'firebrick', 'forestgreen', 'darkorange', 'purple']
        
        for i, column in enumerate(plot_data.columns):
            series = plot_data[column].dropna()
            if len(series) == 0:
                continue
                
            df_plot = pd.DataFrame({
                'Fecha': series.index,
                'Valor': series.values
            })
            
            display_name = column.split('_', 1)[1] if '_' in column else column
            
            curve = hv.Curve(df_plot, 'Fecha', 'Valor', label=display_name)
            
            curve = curve.opts(
                width=config['width'],
                height=config['height'],
                ylabel=config['ylabel'],
                color=colors[i % len(colors)],
                line_width=config['line_width'],
                show_grid=True,
                tools=['hover', 'pan', 'wheel_zoom', 'box_zoom', 'reset', 'save'],
                active_tools=['wheel_zoom']
            )
            
            curves.append(curve)
        
        if not curves:
            return "No hay datos válidos para graficar"
        
        # Crear título
        if title is None:
            station_info = station_display if station_name else f"{len(curves)} estaciones"
            title = f'{station_info} - Serie Temporal de {data_type}'
        
        # Combinar curvas
        if len(curves) == 1:
            plot = curves[0].opts(title=title)
        else:
            plot = hv.Overlay(curves).opts(title=title)
        
        # Estilo adicional
        style = dict(
            Title=dict(text_font_size='14pt', align='center'),
            Axis=dict(axis_line_color='black', axis_label_text_font_size='12pt'),
            TickLabel=dict(text_font_size='10pt'),
        )
        
        return plot.opts(opts.Curve(**style))
    
    @staticmethod
    def monthly_hydroplot(data: pd.DataFrame, data_type: str = 'flow', 
                         title: Optional[str] = None, **kwargs):
        """
        Boxplot mensual con HoloViews
        
        Parameters
        ----------
        data : pandas DataFrame
            Datos diarios
        data_type : str, default 'flow'
            Tipo de datos: 'flow' o 'prec'
        title : str, optional
            Título personalizado
        **kwargs : opciones de estilo adicionales
            
        Returns
        -------
        Union[hv.BoxWhisker, str]
            Gráfico HoloViews o mensaje de error
        """
        if not HOLOVIEWS_AVAILABLE:
            return "HoloViews no está instalado. Ejecuta: pip install holoviews bokeh"
        
        # Preparar datos
        plot_data = []
        month_names = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                      'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        
        for column in data.columns:
            series = data[column].dropna()
            for date, value in series.items():
                plot_data.append({
                    'Mes': month_names[date.month - 1],
                    'Valor': value,
                    'Estación': column.split('_', 1)[1] if '_' in column else column
                })
        
        if not plot_data:
            return "No hay datos válidos para graficar"
            
        df_plot = pd.DataFrame(plot_data)
        
        # Crear boxplot
        boxes = hv.BoxWhisker(df_plot, 'Mes', 'Valor', label='Distribución Mensual')
        
        # Configuración por defecto
        defaults = {
            'flow': {
                'ylabel': 'Caudal [m³/s]',
                'title': 'Distribución Mensual de Caudal',
                'color': 'lightsteelblue'
            },
            'prec': {
                'ylabel': 'Precipitación [mm]', 
                'title': 'Distribución Mensual de Precipitación',
                'color': 'lightblue'
            }
        }
        
        config = defaults.get(data_type, defaults['flow'])
        config.update({
            'width': 800,
            'height': 400,
            'title': title or config['title'],
            'show_grid': True,
            'box_fill_color': config['color'],
            'invert_axes': False,
            'tools': ['hover', 'pan', 'wheel_zoom', 'box_zoom', 'reset', 'save']
        })
        config.update(kwargs)
        
        plot = boxes.opts(opts.BoxWhisker(**config))
        
        return plot
    
    # ========== MÉTODOS UTILITARIOS ==========
    
    @staticmethod
    def adjust_map_position(fig, move_lon: float = 0, move_lat: float = 0):
        """
        Ajustar posición del mapa
        
        Parameters
        ----------
        fig : folium.Map
            Mapa a ajustar
        move_lon : float, default 0
            Grados a mover longitudinalmente
        move_lat : float, default 0
            Grados a mover latitudinalmente
            
        Returns
        -------
        folium.Map
            Mapa ajustado
        """
        if not FOLIUM_AVAILABLE:
            return "Folium no está instalado"
        
        current_location = fig.location
        new_lon = current_location[1] + move_lon
        new_lat = current_location[0] + move_lat
        fig.location = [new_lat, new_lon]
        
        return fig
    
    @staticmethod
    def set_map_center(fig, lon: float, lat: float):
        """
        Establecer centro exacto del mapa
        
        Parameters
        ----------
        fig : folium.Map
            Mapa a ajustar
        lon : float
            Longitud del centro
        lat : float
            Latitud del centro
            
        Returns
        -------
        folium.Map
            Mapa ajustado
        """
        if not FOLIUM_AVAILABLE:
            return "Folium no está instalado"
        
        fig.location = [lat, lon]
        return fig
    
    @staticmethod
    def is_folium_available() -> bool:
        """
        Verificar si Folium está disponible
        
        Returns
        -------
        bool
            True si Folium está instalado
        """
        return FOLIUM_AVAILABLE
    
    @staticmethod
    def is_holoviews_available() -> bool:
        """
        Verificar si HoloViews está disponible
        
        Returns
        -------
        bool
            True si HoloViews está instalado
        """
        return HOLOVIEWS_AVAILABLE
    
    @staticmethod
    def get_plotting_colors(n_colors: int) -> List[str]:
        """
        Obtener lista de colores distintos
        
        Parameters
        ----------
        n_colors : int
            Número de colores necesarios
            
        Returns
        -------
        list
            Lista de nombres de colores
        """
        base_colors = ['navy', 'firebrick', 'forestgreen', 'darkorange', 'purple', 
                      'brown', 'pink', 'gray', 'olive', 'cyan']
        
        if n_colors <= len(base_colors):
            return base_colors[:n_colors]
        else:
            return base_colors + ['teal', 'maroon', 'gold', 'lightblue'] * (n_colors // len(base_colors) + 1)
    
    @staticmethod
    def export_plot(plot, filename: str, format: str = 'png', 
                   width: int = 800, height: int = 400):
        """
        Exportar gráfico a archivo
        
        Parameters
        ----------
        plot : objeto gráfico
            Gráfico a exportar
        filename : str
            Nombre del archivo
        format : str, default 'png'
            Formato de exportación
        width : int, default 800
            Ancho en píxeles
        height : int, default 400
            Alto en píxeles
        """
        # Para gráficos Plotly
        if hasattr(plot, 'write_image'):
            try:
                plot.write_image(filename, width=width, height=height)
                print(f"✅ Gráfico Plotly exportado: {filename}")
                return
            except Exception as e:
                print(f"⚠️ Error exportando Plotly: {e}")
                # Guardar como HTML
                if filename.endswith('.png'):
                    html_filename = filename.replace('.png', '.html')
                else:
                    html_filename = filename + '.html'
                plot.write_html(html_filename)
                print(f"✅ Gráfico guardado como HTML: {html_filename}")
                return
        
        # Para gráficos HoloViews
        if HOLOVIEWS_AVAILABLE and hasattr(hv, 'save'):
            try:
                hv.save(plot, filename, fmt=format)
                print(f"✅ Gráfico HoloViews exportado: {filename}")
                return
            except Exception as e:
                print(f"⚠️ Error exportando HoloViews: {e}")
        
        # Si es string (mensaje de error)
        if isinstance(plot, str):
            print(f"⚠️ {plot}")
            return
        
        print(f"⚠️ Tipo de gráfico no soportado para exportación: {type(plot)}")