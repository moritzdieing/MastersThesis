import ee

ee.Authenticate()
ee.Initialize()

lat_min, lat_max = 45.5, 48.0
lon_min, lon_max = 5.8, 10.6

bbox = ee.Geometry.BBox(lon_min, lat_min, lon_max, lat_max)
collection = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL") \
    .filterBounds(bbox) \
    .filterDate('2024-01-01','2025-01-01')

image = collection.first()

# Optional: print metadata
print(image.getInfo())
clipped = image.clip(bbox)

task = ee.batch.Export.image.toDrive(
    image = clipped,
    description = 'alphaearth_bbox_export',
    folder = 'EarthEngineExports',    # Creates folder in Google Drive
    fileNamePrefix = 'alphaearth_bbox',
    region = bbox,
    scale = 10,                       # native resolution
    maxPixels = 1e13                  # increase if your area is large
)

task.start()