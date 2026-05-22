import os
import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.merge import merge
from rasterio.mask import mask
from shapely.geometry import Point
from pathlib import Path

# Параметры (настройте пути)
PARQUET_PATH = "data_traffic_accidents_126_parquet/accidents_all_regions_126_v20260401.parquet"
TILES_FOLDER = "strm_frames"
GPKG_BOUNDARY_PATH = "siberian-fed-district.gpkg"
OUTPUT_GPKG = "krasnoyarsk_vector.gpkg"
OUTPUT_RASTER = "srtm_krasnoyarsk_clipped.tif"
BUFFER_METERS = 10

WGS84 = "EPSG:4326"
UTM_KRASNOYARSK = "EPSG:32646"

# Загрузка границы города
print("Загрузка границы Красноярска...")
places = gpd.read_file(GPKG_BOUNDARY_PATH, layer="gis_osm_places_a_free")
city_boundary = places[places['name'] == 'Красноярск'].copy()

if city_boundary.empty:
    admin = gpd.read_file(GPKG_BOUNDARY_PATH, layer="gis_osm_adminareas_a_free")
    city_boundary = admin[admin['name'] == 'Красноярск'].copy()

if city_boundary.empty:
    raise ValueError("Граница Красноярска не найдена в файле siberian-fed-district.gpkg")

city_boundary_wgs84 = city_boundary.to_crs(WGS84)

# Создание буфера 10 м
print(f"Создание буфера {BUFFER_METERS} м вокруг границы...")
city_boundary_utm = city_boundary.to_crs(UTM_KRASNOYARSK)
buffered_utm = city_boundary_utm.copy()
buffered_utm.geometry = city_boundary_utm.geometry.buffer(BUFFER_METERS)
buffered_wgs84 = buffered_utm.to_crs(WGS84)

# Обработка ДТП
print("Обработка данных ДТП...")
df = pd.read_parquet(PARQUET_PATH)
print(f"  Исходное количество записей: {len(df)}")

df = df[df['region'] == 'Красноярский край'].copy()
print(f"  После фильтра по региону: {len(df)}")

df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
df = df[(df['datetime'] >= '2023-01-01') & (df['datetime'] <= '2026-01-01')]
print(f"  После фильтра по дате: {len(df)}")

df = df.dropna(subset=['longitude', 'latitude'])
print(f"  После удаления пропусков координат: {len(df)}")

geometry = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]
dtp_gdf = gpd.GeoDataFrame(df, geometry=geometry, crs=WGS84)

dtp_clipped = gpd.clip(dtp_gdf, buffered_wgs84)
print(f"  После обрезки по буферу: {len(dtp_clipped)} точек ДТП")

# Обработка дорог
print("Обработка дорожной сети...")
roads = gpd.read_file(GPKG_BOUNDARY_PATH, layer="gis_osm_roads_free")
print(f"  Исходное количество сегментов: {len(roads)}")

if roads.crs != buffered_wgs84.crs:
    buffered_for_roads = buffered_wgs84.to_crs(roads.crs)
else:
    buffered_for_roads = buffered_wgs84

roads_clipped = gpd.clip(roads, buffered_for_roads)
roads_clipped = roads_clipped.to_crs(WGS84)
print(f"  После обрезки по буферу: {len(roads_clipped)} сегментов")

# Обработка растра SRTM
print("Обработка растра SRTM...")
tif_files = list(Path(TILES_FOLDER).glob("*.tif"))
if not tif_files:
    raise FileNotFoundError(f"Не найдено файлов .tif в папке {TILES_FOLDER}")

print(f"  Найдено тайлов: {len(tif_files)}")

src_files = [rasterio.open(f) for f in tif_files]
mosaic, out_transform = merge(src_files)
for src in src_files:
    src.close()

# Метаданные для объединённого растра
with rasterio.open(tif_files[0]) as first_src:
    out_meta = first_src.meta.copy()
out_meta.update({
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": out_transform
})

# Создаём временный in-memory файл для маскирования
with rasterio.io.MemoryFile() as memfile:
    with memfile.open(**out_meta) as dataset:
        dataset.write(mosaic)
        
        # Подготовка геометрии в CRS растра
        buffered_raster_crs = buffered_wgs84.to_crs(dataset.crs)
        
        # Обрезка
        out_image, out_transform = mask(dataset, buffered_raster_crs.geometry, crop=True)
        
        # Метаданные для обрезанного растра
        clipped_meta = dataset.meta.copy()
        clipped_meta.update({
            "height": out_image.shape[1],
            "width": out_image.shape[2],
            "transform": out_transform
        })
        
        # Сохранение на диск
        with rasterio.open(OUTPUT_RASTER, 'w', **clipped_meta) as dst:
            dst.write(out_image)

print(f"  Растр сохранён: {OUTPUT_RASTER}")

# Сохранение векторных слоёв в GeoPackage
if os.path.exists(OUTPUT_GPKG):
    os.remove(OUTPUT_GPKG)
    print(f"  Старый файл {OUTPUT_GPKG} удалён")

dtp_clipped.to_file(OUTPUT_GPKG, layer="dtp_points", driver="GPKG")
roads_clipped.to_file(OUTPUT_GPKG, layer="roads", driver="GPKG")
city_boundary_wgs84.to_file(OUTPUT_GPKG, layer="city_boundary", driver="GPKG")

print(f"\nГотово! Файлы созданы:")
print(f"  Векторные данные: {OUTPUT_GPKG} (слои: dtp_points, roads, city_boundary)")
print(f"  Растр высот: {OUTPUT_RASTER}")