# mapviewer

Run Map Viewer's tools from Python: single, piped or in batches. The API, scripts
and the model builder are meant to use this one package, so that a tool behaves
the same everywhere. It has no dependencies.

**Status:** the framework works and is tested. The package has no GIS tools yet:
`mapviewer.tools` is empty until they are added. `mapviewer.catalogue()` lists
the planned ones.

## Define a tool

```python
from mapviewer import Param, Port, tools


@tools.tool(
    "gaussian_smoothing",
    "Gaussian smoothing",
    inputs=[Port("raster", "raster")],
    outputs=[Port("result", "raster")],
    params=[Param("sigma", "number", minimum=0, help="Width in pixels")],
)
def gaussian_smoothing(context, raster, sigma):
    """Smooth a raster. This text becomes the help section of the dialog."""
    context.log(f"Sigma {sigma}")
    context.progress(0.5)  # also stops here if the run was cancelled
    return ndimage.gaussian_filter(raster, sigma)
```

`tool.describe()` returns the inputs, outputs, settings and help as JSON data, which
is what the dialog needs.

## Run and pipe

```python
smooth = tools.gaussian_smoothing(raster, sigma=2)

model = tools.gaussian_smoothing.step(sigma=2) | tools.group_regions.step()
regions = model(raster)
```

`|` sends the first output of a tool to the first input of the next. Other
inputs, such as an overlay layer, become inputs of the pipeline.

## Pipelines with branches

```python
from mapviewer import Param, Pipeline, Port

p = Pipeline("Large parcels near roads")
parcels = p.add_input(Port("parcels", "vector"))
roads = p.add_input(Port("roads", "vector"))
distance = p.add_param(Param("distance", "number", default=50))
near = p.add("buffer", layer=roads, distance=distance)
clipped = p.add("clip", layer=parcels, overlay=near)
p.set_output("result", clipped)

p.problems()  # everything that is missing or does not fit
text = p.to_json()  # save it; Pipeline.from_json(text) opens it again
```

A step can keep extra data in `meta`, such as its position in the model builder.
`p.as_tool("my_tool")` turns a pipeline into a tool for other pipelines.

## Batches

```python
from mapviewer import expand, run_batch

results = run_batch(p, expand(parcels=[a, b, c], roads=roads, distance=50), workers=3)
for r in results:
    print(r.index, r.status, r.error)
```

`expand` pairs lists item by item; `expand("product", ...)` makes every
combination. An item that fails does not stop the others, unless
`stop_on_error=True`. `workers` runs items in threads, which helps for tools that
wait for the database, a program or a library that releases Python's lock.
