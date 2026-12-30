# GIS and table tools

The tools sidebar, the API and scripts share one Python package,
`backend/packages/mapviewer`; the model builder will use it too. It has the
framework to define, pipe and batch tools, a list of 1,165 planned tools
(`catalogue.csv`), and the tools themselves (`library/`). **1,110 of the planned
tools can be run**, among them 445 of the 451 most important ones (stage 1).

In the app, the "Tools" button in the header or the `T` key opens a panel with the
tools. Planned tools are listed there too, but cannot be opened.
`GET /api/tools` says which tools are available; see the [HTTP API](api.md).

QGIS (native and GDAL algorithms) was used as the reference for what a GIS user
expects. Mesh, metadata, project and model-builder algorithms were left out,
because the app has nothing they could work on.

## Categories

| Category | Planned | Ready | Stage 1 | Stage 1 ready |
| -------- | ------: | ----: | ------: | ------------: |
| Vector geometry | 161 | 154 | 67 | 67 |
| Vector overlay and proximity | 46 | 46 | 28 | 28 |
| Vector selection and extraction | 29 | 29 | 17 | 17 |
| Vector creation and sampling | 35 | 35 | 12 | 12 |
| Spatial statistics | 41 | 40 | 9 | 9 |
| Geometry checks and repair | 44 | 44 | 18 | 18 |
| Attribute table | 94 | 87 | 46 | 44 |
| Table tools | 59 | 57 | 26 | 25 |
| Raster management | 71 | 67 | 33 | 33 |
| Raster analysis | 88 | 86 | 35 | 35 |
| Terrain and hydrology | 65 | 64 | 25 | 25 |
| Interpolation and density | 25 | 25 | 9 | 9 |
| Image processing | 69 | 69 | 20 | 20 |
| Remote sensing | 67 | 67 | 20 | 20 |
| Network analysis | 24 | 24 | 10 | 10 |
| Point clouds | 70 | 68 | 21 | 21 |
| 3D | 20 | 20 | 2 | 2 |
| Projections | 14 | 14 | 7 | 7 |
| Import, export and web | 48 | 45 | 24 | 24 |
| Database | 19 | 5 | 2 | 2 |
| Machine learning | 76 | 64 | 20 | 17 |
| **Total** | **1,165** | **1,110** | **451** | **445** |

Stage 1 is what most users need, stage 2 is regular GIS work, stage 3 is for
specialists.

Most of the missing stage 1 tools need a new library or a new kind of data (see
[Dependencies to add](#dependencies-to-add)). Three were left out on purpose:

- "Create attribute index" and "Create spatial index": a tool returns a new table,
  which cannot carry an index. Every layer gets its spatial indexes anyway.
- "SQL query": it would let anyone read the whole database. It needs a role that
  can only read the chosen layers.

## Columns

| Column | Meaning |
| ------ | ------- |
| `id` | Stable identifier, for URLs and saved settings |
| `name`, `description` | Shown in the sidebar and in the dialog |
| `category`, `group` | The two levels of the sidebar tree |
| `engine` | What does the work: `postgis`, `sfcgal`, `postgresql`, `gdal`, `ogr`, `laspy`, `opencv`, `numpy`, `scipy`, `numexpr`, `rasterio`, `sklearn`, `onnxruntime`, `pyproj`, `pillow` or `python` |
| `functions` | Main functions, SQL statements or programs, separated by <code>&#124;</code> |
| `inputs` | One entry per input, separated by <code>&#124;</code>: `vector`, `raster`, `table`, `point_cloud`, `model`, `file`, `url` or `none`. `+` means one or more. |
| `output` | As for inputs, or `selection` or `report`. `+` means several. |
| `delivery` | Choices offered for the result: `new` (saved on the server), `in_place` (changes the input), `export` (download), `report` (shown in the dialog), `selection` |
| `stage` | 1, 2 or 3 |

A `table` input also accepts the attributes of a vector layer. Every layer input
also accepts a file. A `model` is a trained machine learning model: one tool
trains it, others evaluate it or use it to predict.

## Pipes, batches and scripts

- **Tools** declare their inputs, outputs and settings. The dialog, its help
  section and the API are generated from that (`Tool.describe()`).
- **Pipelines** connect tools. They can branch and join, have inputs and settings
  of their own, are checked before they run, and are saved as JSON. The API runs
  them; a visual model builder will edit them.
- **Batches** run a tool or a pipeline for many inputs or settings. One failure
  does not stop the others.
- **Logs, progress and cancelling** work across all steps and items.

The `README.md` of the package has examples.

## How tools behave

- **Distances and areas** are true metres. Layers keep their own coordinate system.
  If it is in degrees or EPSG:3857, where lengths are stretched about 1.41 times at
  45°, tools measure on the ellipsoid or in the UTM zone in the middle of the layer.
  Some refuse layers that are too wide for one zone.
- **Several inputs** are transformed to the coordinate system of the first.
- **Inputs are never changed** while a tool runs. The result replaces the layer at the
  end, in one transaction, if "edit in place" was chosen, and only if nobody changed
  the layer in the meantime. This cannot be undone.
- **Features without a geometry** are left out of results that have new shapes, and
  kept by tools that change attributes.
- **Heights.** New points, such as where two lines cross, get a height between those of
  their neighbours. If only some features of a result have heights, all heights are left
  out, and the log says so.
- **Rasters beyond 180°.** Rasters in degrees may cross the 180th meridian or go from
  0° to 360°. Tools find the same places in them as in rasters and layers from -180° to
  180°. An extent can only cut out one piece, so if it covers both ends of such a
  raster, the larger part is used.
- **Limits.** Hydrology and cost tools take rasters up to 9 million cells, other tools
  that need the whole raster up to 50 million. Two runs work at the same time
  (`MAX_CONCURRENT_RUNS`); others wait.
- **Files from users** are only opened as the format their name says, and GDAL programs
  cannot reach the network.
- **Web addresses** are loaded by the package itself and never by GDAL. The host and
  every redirect must be public, so tools cannot reach servers in the internal
  network. Proxies are not used: a server that needs one cannot run the web tools.
- **Conditions and formulas** typed by users go through the expression language or a
  strict list of allowed functions, never into SQL or Python directly.

## Still to solve

- **Point clouds** need a layer type and storage.
- **Models from others.** Only ONNX files may be imported. Python's pickle files
  can run any code when they are opened, so they must never be accepted.

## Dependencies to add

| For | Needed |
| --- | ------ |
| `gdal` | Nothing for most tools. The image has GDAL 3.10 from Debian trixie, while CI tests with 3.12, so the tools use the classic programs; the new `gdal raster …` commands start with 3.11. |
| `pdal` | The `pdal` program in the backend image |
| `onnxruntime` | `onnxruntime`, which has no build for Python 3.15 yet (December 2026), and trained networks: buildings, roads and trees need a model that suits the images, and its licence must allow the use |
| `sfcgal` | The `postgis_sfcgal` extension |
| Comparing text | The `unaccent`, `pg_trgm`, `fuzzystrmatch` and `hstore` extensions, through a migration |
