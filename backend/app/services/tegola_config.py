"""Tegola configuration management service.

This module provides functionality to automatically update the Tegola
configuration file when vector layers are ingested. It adds map entries
for each ingested layer so that Tegola can serve vector tiles without
manual configuration.

The service reads the existing Tegola config, adds new layer entries
to the map configuration, and writes it back. Tegola will need to be
reloaded (via signal or restart) to pick up the changes.

Example:
    Add a layer to Tegola config:
        >>> from app.services.tegola_config import add_layer_to_tegola_config
        >>> from app.core.config import get_settings
        >>> from pathlib import Path

        >>> settings = get_settings()
        >>> add_layer_to_tegola_config(
        ...     layer_name="cities",
        ...     table_name="cities",
        ...     geom_type="Point",
        ...     config_path=Path("infra/tegola-config.toml")
        ... )
        >>> # Layer "cities" is now available in Tegola config
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib


def add_layer_to_tegola_config(
    layer_name: str,
    table_name: str,
    geom_type: str,
    config_path: pathlib.Path,
) -> None:
    """Add a vector layer entry to the Tegola configuration file.

    Reads the existing Tegola config, adds a new layer entry under the
    first map's layers section, and writes it back. The layer entry
    follows the standard Tegola format with SQL template for dynamic
    layer name substitution.

    Args:
        layer_name: Name of the layer (used in Tegola map).
        table_name: PostGIS table name (must match ingested table).
        geom_type: Geometry type (Point, LineString, Polygon, etc.).
        config_path: Path to the Tegola configuration file (TOML format).

    Raises:
        FileNotFoundError: If the config file doesn't exist.
        ValueError: If the config file format is invalid.

    Example:
        Add a cities layer:
            >>> add_layer_to_tegola_config(
            ...     layer_name="cities",
            ...     table_name="cities",
            ...     geom_type="Point",
            ...     config_path=Path("infra/tegola-config.toml")
            ... )

        The config will be updated with:
            [[maps.layers]]
            name = "cities"
            provider_layer = "postgis.cities"
            geometry_type = "Point"
            id_fieldname = "gid"
            sql = "SELECT gid, geom FROM cities"
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Tegola config file not found: {config_path}")

    content = config_path.read_text(encoding="utf-8")

    layer_pattern = rf'\[\[maps\.layers\]\]\s+name\s*=\s*["\']?{re.escape(layer_name)}["\']?'
    if re.search(layer_pattern, content, re.IGNORECASE):
        return

    maps_pattern = r"\[\[maps\]\]"
    maps_match = re.search(maps_pattern, content)
    if not maps_match:
        raise ValueError("No [[maps]] section found in Tegola config")

    layers_pattern = r"\[\[maps\.layers\]\]"
    layers_matches = list(re.finditer(layers_pattern, content))

    if layers_matches:
        last_layer_pos = layers_matches[-1].end()
        next_section = re.search(r"\n\[\[", content[last_layer_pos:])
        if next_section:
            insert_pos = last_layer_pos + next_section.start()
        else:
            insert_pos = len(content)
    else:
        insert_pos = maps_match.end()

    if not geom_type:
        normalized_geom_type = "Geometry"
    else:
        geom_lower = geom_type.lower()
        geom_type_map = {
            "point": "Point",
            "linestring": "LineString",
            "polygon": "Polygon",
            "multipoint": "MultiPoint",
            "multilinestring": "MultiLineString",
            "multipolygon": "MultiPolygon",
            "geometrycollection": "GeometryCollection",
        }
        normalized_geom_type = geom_type_map.get(
            geom_lower, geom_type.capitalize()
        )

    sql_content = (
        "    SELECT\n      gid,\n      geom\n    FROM %s\n  "  # noqa: UP031
        % table_name
    )
    new_layer = (
        f"""  [[maps.layers]]
  name = "{layer_name}"
  provider_layer = "postgis.{table_name}"
  geometry_type = "{normalized_geom_type}"
  id_fieldname = "gid"
  sql = \"\"\"
  %s
  \"\"\"
"""
        % sql_content
    )

    updated_content = content[:insert_pos] + new_layer + content[insert_pos:]
    config_path.write_text(updated_content, encoding="utf-8")
