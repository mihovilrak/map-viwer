# Sample Data

This directory contains sample geospatial datasets for testing and demonstration purposes.

## Vector Datasets

- **points_wgs84.geojson**: Point features in WGS84 (EPSG:4326) - tests transformation from geographic CRS
- **lines_utm33n.geojson**: LineString features in UTM Zone 33N (EPSG:32633) - tests transformation from projected CRS
- **polygons_3857.geojson**: Polygon features already in Web Mercator (EPSG:3857) - tests handling of data already in target CRS

## Raster Datasets

- **raster_wgs84.tif**: Small test raster in WGS84 (EPSG:4326) - tests raster transformation

## Usage

These datasets can be used for:
- Manual testing via the web interface
- Integration tests
- Demonstrating CRS transformation capabilities
- Validating ingestion workflows

All datasets are small and designed for testing purposes.

