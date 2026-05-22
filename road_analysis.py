import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Point
from shapely.ops import substring, linemerge
import rasterio
from rasterio.warp import reproject, Resampling
import folium
from folium.plugins import MarkerCluster
import os

# ========== ПАРАМЕТРЫ ==========
DANGER_BUFFER_METERS = 5          # буфер вокруг опасных участков и ДТП
SEGMENT_LENGTH = 50                # длина сегмента для расчёта уклонов (м)
SIMPLIFY_TOLERANCE = 5             # упрощение геометрии дорог (м)
UTM_CRS = "EPSG:32646"             # UTM зона 46N (Красноярск)
WGS84_CRS = "EPSG:4326"

# Файлы
VECTOR_FILE = "krasnoyarsk_vector.gpkg"
DEM_PATH = "srtm_krasnoyarsk_clipped.tif"
OUTPUT_DANGER_GPKG = "danger_zones.gpkg"
OUTPUT_MAP = "danger_map.html"

# Нормативы радиусов (м) по категориям дорог (Приказ Минстроя)
RADIUS_LIMITS = {
    "Магистральные улицы общегородского значения": 230,
    "Магистральные городские дороги скоростного движения": 430,
    "Магистральные улицы районного значения": 110,
    "Улицы и дороги местного значения": 110,
    "Улицы в зонах жилой застройки (местного значения)": 110,
    "Улицы и дороги в производственных/коммунальных зонах": 110
}

# Нормативы уклонов (промилле)
SLOPE_LIMITS = {
    "Магистральные улицы общегородского значения": 65,
    "Магистральные городские дороги скоростного движения": 55,
    "Магистральные улицы районного значения": 70,
    "Улицы и дороги местного значения": 70,
    "Улицы в зонах жилой застройки (местного значения)": 80,
    "Улицы и дороги в производственных/коммунальных зонах": 60
}

# Классификация дорог (автомобильные)
MOTOR_CLASSES = ['trunk', 'trunk_link', 'primary', 'primary_link', 'secondary',
                 'secondary_link', 'tertiary', 'tertiary_link', 'residential',
                 'living_street', 'service', 'unclassified']

# Словарь для сопоставления fclass -> категория (из вашего кода)
FCLASS_TO_CATEGORY = {
    'trunk': 'Магистральные городские дороги скоростного движения',
    'trunk_link': 'Магистральные городские дороги скоростного движения',
    'primary': 'Магистральные улицы общегородского значения',
    'primary_link': 'Магистральные улицы общегородского значения',
    'secondary': 'Магистральные улицы районного значения',
    'secondary_link': 'Магистральные улицы районного значения',
    'tertiary': 'Улицы и дороги местного значения',
    'tertiary_link': 'Улицы и дороги местного значения',
    'unclassified': 'Улицы и дороги местного значения',
    'residential': 'Улицы в зонах жилой застройки (местного значения)',
    'living_street': 'Улицы в зонах жилой застройки (местного значения)',
    'service': 'Улицы и дороги в производственных/коммунальных зонах',
    'track': 'Дороги местного значения (грунтовые)',
    'pedestrian': 'Пешеходные улицы и площади (исключить)',
    'footway': 'Пешеходные дорожки (исключить)',
    'path': 'Пешеходные дорожки (исключить)',
    'steps': 'Пешеходные лестницы (исключить)',
    'cycleway': 'Велосипедные дорожки (исключить)'
}


def calculate_radius(p1, p2, p3):
    """Радиус кривизны по трём точкам (в декартовых координатах)."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    a = np.hypot(x2 - x1, y2 - y1)
    b = np.hypot(x3 - x2, y3 - y2)
    c = np.hypot(x3 - x1, y3 - y1)
    if a < 1e-3 or b < 1e-3:
        return None
    s = (a + b + c) / 2.0
    area_sq = s * (s - a) * (s - b) * (s - c)
    if area_sq <= 0:
        return float('inf')
    area = np.sqrt(area_sq)
    return (a * b * c) / (4.0 * area)


def get_elevation(x, y, dem_array, transform):
    """Получить высоту из DEM по координатам (в проекции растра)."""
    col, row = ~transform * (x, y)
    col, row = int(col), int(row)
    if 0 <= row < dem_array.shape[0] and 0 <= col < dem_array.shape[1]:
        return dem_array[row, col]
    return np.nan


def split_line_by_length(line, segment_length=SEGMENT_LENGTH):
    """Разделить линию на сегменты заданной длины."""
    segments = []
    line_length = line.length
    if line_length < segment_length:
        return [line] if line_length >= 5 else []
    distances = np.arange(0, line_length, segment_length)
    for start in distances:
        end = min(start + segment_length, line_length)
        if end - start < 5:
            continue
        seg = substring(line, start, end)
        segments.append(seg)
    return segments


def main():
    # 1. Загрузка дорог и подготовка
    print("Загрузка данных...")
    roads = gpd.read_file(VECTOR_FILE, layer='roads')
    
    # Добавляем категории
    roads['road_category'] = roads['fclass'].map(FCLASS_TO_CATEGORY)
    roads['is_motor_road'] = roads['fclass'].isin(MOTOR_CLASSES)
    print(f"Автомобильных дорог: {roads['is_motor_road'].sum()} / {len(roads)}")
    
    # Фильтр и перепроецирование
    motor_roads = roads[roads['is_motor_road']].copy()
    motor_roads = motor_roads.to_crs(UTM_CRS)
    print(f"CRS после перепроецирования: {motor_roads.crs}")
    
    # Explode и упрощение
    motor_roads_exploded = motor_roads.explode(index_parts=False).reset_index(drop=True)
    motor_roads_exploded["geometry"] = motor_roads_exploded.geometry.simplify(
        tolerance=SIMPLIFY_TOLERANCE, preserve_topology=True
    )
    # Удаляем пустые или слишком короткие линии
    motor_roads_exploded = motor_roads_exploded[motor_roads_exploded.geometry.length > 5]
    
    # 2. Расчёт опасных радиусов кривизны
    print("Расчёт радиусов кривизны...")
    radius_records = []
    for idx, row in motor_roads_exploded.iterrows():
        coords = list(row.geometry.coords)
        if len(coords) < 3:
            continue
        for i in range(1, len(coords) - 1):
            radius = calculate_radius(coords[i-1], coords[i], coords[i+1])
            if radius is None or radius < 1 or radius > 5000:
                continue
            radius_records.append({
                "road_id": idx,
                "road_category": row["road_category"],
                "fclass": row["fclass"],
                "radius_m": radius,
                "geometry": Point(coords[i])
            })
    radius_gdf = gpd.GeoDataFrame(radius_records, geometry="geometry", crs=UTM_CRS)
    # Отметка опасных
    radius_gdf["danger_type"] = "radius"
    radius_gdf["danger_radius"] = radius_gdf["radius_m"] < radius_gdf["road_category"].map(RADIUS_LIMITS).fillna(np.inf)
    danger_radius = radius_gdf[radius_gdf["danger_radius"]].copy()
    danger_radius.geometry = danger_radius.geometry.buffer(DANGER_BUFFER_METERS)
    print(f"Опасных поворотов: {len(danger_radius)}")
    
    # 3. Расчёт уклонов по сегментам
    print("Расчёт уклонов (DEM)...")
    # Загружаем DEM и перепроецируем в UTM
    with rasterio.open(DEM_PATH) as src:
        transform, width, height = rasterio.warp.calculate_default_transform(
            src.crs, UTM_CRS, src.width, src.height, *src.bounds
        )
        dem_utm = np.zeros((height, width), dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dem_utm,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=UTM_CRS,
            resampling=Resampling.bilinear
        )
        dem_transform = transform
    
    # Создаём сегменты дорог
    segment_records = []
    for idx, row in motor_roads_exploded.iterrows():
        geom = row.geometry
        if geom.length < 10:
            continue
        segs = split_line_by_length(geom, SEGMENT_LENGTH)
        for seg in segs:
            if seg.length < 30:
                continue
            segment_records.append({
                "road_id": idx,
                "road_category": row["road_category"],
                "fclass": row["fclass"],
                "geometry": seg
            })
    segments_gdf = gpd.GeoDataFrame(segment_records, geometry="geometry", crs=UTM_CRS)
    
    # Расчёт уклонов по сегментам
    slopes = []
    for _, row in segments_gdf.iterrows():
        coords = list(row.geometry.coords)
        if len(coords) < 2:
            slopes.append(np.nan)
            continue
        x1, y1 = coords[0]
        x2, y2 = coords[-1]
        z1 = get_elevation(x1, y1, dem_utm, dem_transform)
        z2 = get_elevation(x2, y2, dem_utm, dem_transform)
        if np.isnan(z1) or np.isnan(z2):
            slopes.append(np.nan)
            continue
        delta_h = abs(z2 - z1)
        length = row.geometry.length
        if length == 0:
            slopes.append(np.nan)
            continue
        slope = (delta_h / length) * 1000
        if slope > 300:   # отсекаем аномалии
            slopes.append(np.nan)
        else:
            slopes.append(slope)
    segments_gdf["slope_permille"] = slopes
    segments_gdf = segments_gdf.dropna(subset=["slope_permille"])
    segments_gdf = segments_gdf[(segments_gdf["slope_permille"] >= 0) & (segments_gdf["slope_permille"] <= 300)]
    
    # Отметка опасных уклонов
    segments_gdf["danger_type"] = "slope"
    segments_gdf["danger_slope"] = (segments_gdf["slope_permille"] > 
                                     segments_gdf["road_category"].map(SLOPE_LIMITS).fillna(80))
    danger_slope = segments_gdf[segments_gdf["danger_slope"]].copy()
    danger_slope.geometry = danger_slope.geometry.buffer(DANGER_BUFFER_METERS)
    print(f"Опасных уклонов: {len(danger_slope)}")
    
    # 4. Объединение опасных зон
    danger_zones = gpd.GeoDataFrame(
        pd.concat([danger_radius[["danger_type", "geometry"]],
                   danger_slope[["danger_type", "geometry"]]], ignore_index=True),
        crs=UTM_CRS
    )
    # Сохраняем опасные зоны в GPKG
    danger_zones.to_file(OUTPUT_DANGER_GPKG, layer="danger_zones", driver="GPKG")
    print(f"Опасные зоны сохранены в {OUTPUT_DANGER_GPKG}")
    
    # 5. Анализ ДТП
    dtp_points = gpd.read_file(VECTOR_FILE, layer='dtp_points')
    # Приводим ДТП к UTM для пространственного анализа
    dtp_utm = dtp_points.to_crs(UTM_CRS)
    # Буфер вокруг точек ДТП
    dtp_buffered = dtp_utm.copy()
    dtp_buffered.geometry = dtp_buffered.geometry.buffer(DANGER_BUFFER_METERS)
    # Пространственное соединение
    dtp_in_danger = gpd.sjoin(dtp_buffered, danger_zones, predicate='intersects', how='inner')
    
    # Уникальные ДТП (по id)
    unique_dtp_ids = dtp_in_danger['id'].unique()
    total_dtp = dtp_utm['id'].nunique()
    print(f"\nВсего ДТП: {total_dtp}")
    print(f"ДТП в опасных зонах (буфер {DANGER_BUFFER_METERS} м): {len(unique_dtp_ids)}")
    print(f"Доля: {len(unique_dtp_ids)/total_dtp*100:.2f}%")
    
    # Добавляем флаг в исходный GeoDataFrame
    dtp_points['in_danger'] = dtp_points['id'].isin(unique_dtp_ids)
    
    # Распределение по типам опасностей
    print("\nРаспределение ДТП по типам опасностей:")
    type_counts = dtp_in_danger['danger_type'].value_counts()
    for t, cnt in type_counts.items():
        print(f"  {t}: {cnt} ДТП ({cnt/len(dtp_in_danger)*100:.2f}%)")
    
    # Дополнительная статистика по категориям ДТП
    print("\nКатегории всех ДТП:")
    print(dtp_points['category'].value_counts())
    if len(dtp_in_danger) > 0:
        print("\nКатегории ДТП в опасных зонах:")
        print(dtp_in_danger['category'].value_counts())
    
    # 6. Визуализация в folium
    print("\nСоздание интерактивной карты...")
    # Переводим в WGS84 для отображения
    danger_zones_wgs84 = danger_zones.to_crs(WGS84_CRS)
    dtp_points_wgs84 = dtp_points.to_crs(WGS84_CRS)
    
    # Разделяем по типу опасности
    danger_radius_wgs84 = danger_zones_wgs84[danger_zones_wgs84['danger_type'] == 'radius']
    danger_slope_wgs84 = danger_zones_wgs84[danger_zones_wgs84['danger_type'] == 'slope']
    
    center = [56.015, 92.893]
    m = folium.Map(location=center, zoom_start=12, tiles='OpenStreetMap')
    
    folium.GeoJson(danger_radius_wgs84, name='Опасные повороты',
                   style_function=lambda x: {'color': 'red', 'weight': 2, 'fillOpacity': 0.4}).add_to(m)
    folium.GeoJson(danger_slope_wgs84, name='Опасные уклоны',
                   style_function=lambda x: {'color': 'blue', 'weight': 2, 'fillOpacity': 0.4}).add_to(m)
    
    dtp_cluster = MarkerCluster(name='ДТП').add_to(m)
    for _, row in dtp_points_wgs84.iterrows():
        color = 'orange' if row['in_danger'] else 'gray'
        popup = f"ID: {row['id']}<br>Категория: {row['category']}<br>Дата: {row['datetime']}<br>В опасной зоне: {row['in_danger']}"
        folium.CircleMarker(
            location=[row.geometry.y, row.geometry.x],
            radius=10,
            popup=popup,
            color='black',
            weight=1,
            fill=True,
            fillColor=color,
            fillOpacity=0.9
        ).add_to(dtp_cluster)
    
    folium.LayerControl(collapsed=False).add_to(m)
    
    # Легенда
    legend_html = f'''
    <div style="position: fixed; bottom: 50px; left: 50px; z-index: 1000; background: white; padding: 10px; border: 2px solid black;">
        <p><strong>Легенда</strong></p>
        <p><span style="background: red; width: 20px; display: inline-block;">&nbsp;&nbsp;</span> Опасные повороты</p>
        <p><span style="background: blue; width: 20px; display: inline-block;">&nbsp;&nbsp;</span> Опасные уклоны</p>
        <p><span style="background: orange; width: 20px; display: inline-block;">&nbsp;&nbsp;</span> ДТП в опасных зонах</p>
        <p><span style="background: gray; width: 20px; display: inline-block;">&nbsp;&nbsp;</span> ДТП вне опасных зон</p>
        <p>Буфер: {DANGER_BUFFER_METERS} м</p>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))
    m.save(OUTPUT_MAP)
    print(f"Карта сохранена: {OUTPUT_MAP}")


if __name__ == "__main__":
    main()