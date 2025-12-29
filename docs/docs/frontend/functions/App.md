# Function: App()

[map-viewer](../README.md) / App

> **App**(): `Element`

Defined in: [App.tsx:57](https://github.com/mihovilrak/map-viwer/blob/main/frontend/src/App.tsx#L57)

Main application component for the map viewer.

Displays a list of available layers and renders them on a MapLibre GL map.
Supports both vector (PostGIS) and raster (COG) layers.

## Features

- Fetches layer metadata from backend API (`/api/layers`)
- Displays layers in a sidebar with provider information
- Renders interactive MapLibre GL map with OpenStreetMap base layer
- Supports vector tile layers (PostGIS via Tegola)
- Supports raster tile layers (COG via rio-tiler)
- Click "View" button to zoom to layer extent and add to map

## Map Integration

- Vector layers: Added as vector tile sources with fill and line layers
- Raster layers: Added as raster tile sources
- Automatic zoom to layer bounding box when selected

## Returns

`Element`

React component with sidebar and map view
