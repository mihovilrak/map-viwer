# Type Alias: LayerMetadata

[map-viewer](../README.md) / LayerMetadata

> **LayerMetadata** = `object`

Defined in: [App.tsx:10](https://github.com/mihovilrak/map-viwer/blob/main/frontend/src/App.tsx#L10)

Metadata for a geospatial layer.

## Properties

### id

> **id**: `string`

Defined in: [App.tsx:12](https://github.com/mihovilrak/map-viwer/blob/main/frontend/src/App.tsx#L12)

Unique identifier for the layer.

***

### name

> **name**: `string`

Defined in: [App.tsx:14](https://github.com/mihovilrak/map-viwer/blob/main/frontend/src/App.tsx#L14)

Human-readable layer name.

***

### provider

> **provider**: `"postgis"` \| `"geopackage"` \| `"cog"` \| `"mbtiles"`

Defined in: [App.tsx:16](https://github.com/mihovilrak/map-viwer/blob/main/frontend/src/App.tsx#L16)

Data provider type (postgis, geopackage, cog, or mbtiles).

***

### bbox?

> `optional` **bbox**: \[`number`, `number`, `number`, `number`\]

Defined in: [App.tsx:18](https://github.com/mihovilrak/map-viwer/blob/main/frontend/src/App.tsx#L18)

Bounding box in Web Mercator (EPSG:3857) as [minx, miny, maxx, maxy].
