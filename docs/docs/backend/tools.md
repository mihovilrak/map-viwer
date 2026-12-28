# GIS and table tools

The tools sidebar, scripts and the model builder will share one Python package,
`backend/packages/mapviewer`. It has the framework to define, pipe and batch
tools, and a list of 1,165 planned tools (`catalogue.csv`). **None of the listed
tools can be run yet.**

QGIS (native and GDAL algorithms) was used as the reference for what a GIS user
expects. Mesh, metadata, project and model-builder algorithms were left out,
because the app has nothing they could work on.

## Categories

| Category | Tools | Stage 1 | Stage 2 | Stage 3 |
| -------- | ----: | ------: | ------: | ------: |
| Vector geometry | 161 | 67 | 57 | 37 |
| Vector overlay and proximity | 46 | 28 | 13 | 5 |
| Vector selection and extraction | 29 | 17 | 10 | 2 |
| Vector creation and sampling | 35 | 12 | 18 | 5 |
| Spatial statistics | 41 | 9 | 18 | 14 |
| Geometry checks and repair | 44 | 18 | 23 | 3 |
| Attribute table | 94 | 46 | 33 | 15 |
| Table tools | 59 | 26 | 24 | 9 |
| Raster management | 71 | 33 | 25 | 13 |
| Raster analysis | 88 | 35 | 32 | 21 |
| Terrain and hydrology | 65 | 25 | 26 | 14 |
| Interpolation and density | 25 | 9 | 7 | 9 |
| Image processing | 69 | 20 | 26 | 23 |
| Remote sensing | 67 | 20 | 21 | 26 |
| Network analysis | 24 | 10 | 8 | 6 |
| Point clouds | 70 | 21 | 24 | 25 |
| 3D | 20 | 2 | 5 | 13 |
| Projections | 14 | 7 | 5 | 2 |
| Import, export and web | 48 | 24 | 14 | 10 |
| Database | 19 | 2 | 9 | 8 |
| Machine learning | 76 | 20 | 33 | 23 |
| **Total** | **1,165** | **451** | **431** | **283** |

Stage 1 is what most users need, stage 2 is regular GIS work, stage 3 is for
specialists.

## Columns

| Column | Meaning |
| ------ | ------- |
| `id` | Stable identifier, for URLs and saved settings |
| `name`, `description` | Shown in the sidebar and in the dialog |
| `category`, `group` | The two levels of the sidebar tree |
| `engine` | What does the work: `postgis`, `sfcgal`, `postgresql`, `gdal`, `ogr`, `pdal`, `opencv`, `numpy`, `scipy`, `numexpr`, `rasterio`, `sklearn`, `onnxruntime`, `pyproj`, `pillow` or `python` |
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
  of their own, are checked before they run, and are saved as JSON. This is
  what the model builder will edit and the API will accept.
- **Batches** run a tool or a pipeline for many inputs or settings. One failure
  does not stop the others.
- **Logs, progress and cancelling** work across all steps and items.

The `README.md` of the package has examples.

## What the runner has to solve

- **Distances and areas.** Layers keep their own coordinate system. Tools can
  measure in it if it is projected and suits the area. For degrees and for
  EPSG:3857 (all layers uploaded before this change), where lengths are stretched
  about 1.41 times at 45°, they must use the ellipsoid or a local projection.
- **Different coordinate systems.** Tools with several inputs transform the others
  to the system of the first.
- **Data between steps.** Results between steps of a pipeline must be temporary,
  and removed when no later step needs them or the run fails.
- **Tables without geometry.** Ingestion rejects them today. They need a new
  provider next to `postgis` and `cog`.
- **Point clouds.** They need a layer type and storage as well.
- **Editing in place** is only possible if the geometry type stays the same, or
  if the column type is changed too. It must increase `data_version`.
- **Long runs.** `DB_STATEMENT_TIMEOUT_MS` (60 s) is too short for some tools.
  Runs need their own limit, a job with a log, and a way to cancel.
- **Models from others.** Only ONNX files may be imported. Python's pickle files
  can run any code when they are opened, so they must never be accepted.
- **SQL and expressions** typed by users must go through the expression language
  or a read-only role.

## Dependencies to add

| For | Needed |
| --- | ------ |
| `gdal` | Nothing for most tools. The image has GDAL 3.10 from Debian trixie, so the catalogue uses the classic programs; the new `gdal raster …` commands start with 3.11. |
| `pdal` | The `pdal` program in the backend image |
| `scipy` | `scipy` (NumPy, numexpr, rasterio and pyproj are installed already) |
| `sklearn` | `scikit-learn` |
| `onnxruntime` | `onnxruntime`, and trained networks: buildings, roads and trees need a model that suits the images, and its licence must allow the use |
| `opencv` | `opencv-contrib-python-headless`; the contrib build has `ximgproc` |
| `sfcgal` | The `postgis_sfcgal` extension |
| Text and cross tables | The `unaccent`, `pg_trgm`, `fuzzystrmatch`, `tablefunc` and `hstore` extensions, through a migration |
