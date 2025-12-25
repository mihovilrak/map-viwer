"""Unit tests for Tegola configuration management service.

This module tests the automated Tegola configuration update functionality,
ensuring that layer entries are correctly added to the Tegola config file
when vector layers are ingested.
"""

from __future__ import annotations

import pathlib

import pytest

from app.services import tegola_config


def test_add_layer_to_tegola_config_basic(tmp_path: pathlib.Path) -> None:
    """Test adding a basic layer entry to Tegola config."""
    config_file = tmp_path / "tegola-config.toml"
    config_file.write_text(
        """[webserver]
port = ":8080"

[[providers]]
name = "postgis"
type = "postgis"
host = "postgres"
port = 5432
database = "gis"
user = "gis"
password = "gis"
srid = 3857

[[providers.layers]]
name = "cities"
sql = "SELECT gid, geom FROM cities"

[[maps]]
name = "default"
"""
    )

    tegola_config.add_layer_to_tegola_config(
        layer_name="test_layer",
        table_name="test_layer",
        geom_type="Point",
        config_path=config_file,
    )

    content = config_file.read_text()
    assert 'name = "test_layer"' in content
    assert 'provider_layer = "postgis.test_layer"' in content
    assert 'geometry_type = "Point"' in content
    assert "FROM test_layer" in content


def test_add_layer_to_tegola_config_duplicate(tmp_path: pathlib.Path) -> None:
    """Test that adding a duplicate layer doesn't create duplicates."""
    config_file = tmp_path / "tegola-config.toml"
    config_file.write_text(
        """[[maps]]
name = "default"

[[maps.layers]]
name = "existing_layer"
provider_layer = "postgis.existing_layer"
"""
    )

    tegola_config.add_layer_to_tegola_config(
        layer_name="existing_layer",
        table_name="existing_layer",
        geom_type="Point",
        config_path=config_file,
    )

    content_before = config_file.read_text()
    count_before = content_before.count('name = "existing_layer"')

    tegola_config.add_layer_to_tegola_config(
        layer_name="existing_layer",
        table_name="existing_layer",
        geom_type="Point",
        config_path=config_file,
    )

    content_after = config_file.read_text()
    count_after = content_after.count('name = "existing_layer"')

    assert count_after == count_before


def test_add_layer_to_tegola_config_multiple_layers(
    tmp_path: pathlib.Path,
) -> None:
    """Test adding multiple layers to the config."""
    config_file = tmp_path / "tegola-config.toml"
    config_file.write_text(
        """[[maps]]
name = "default"

[[maps.layers]]
name = "layer1"
provider_layer = "postgis.layer1"
"""
    )

    tegola_config.add_layer_to_tegola_config(
        layer_name="layer2",
        table_name="layer2",
        geom_type="LineString",
        config_path=config_file,
    )

    tegola_config.add_layer_to_tegola_config(
        layer_name="layer3",
        table_name="layer3",
        geom_type="Polygon",
        config_path=config_file,
    )

    content = config_file.read_text()
    assert 'name = "layer1"' in content
    assert 'name = "layer2"' in content
    assert 'name = "layer3"' in content
    assert 'geometry_type = "LineString"' in content
    assert 'geometry_type = "Polygon"' in content


def test_add_layer_to_tegola_config_geometry_type_normalization(
    tmp_path: pathlib.Path,
) -> None:
    """Test that geometry types are normalized correctly."""
    config_file = tmp_path / "tegola-config.toml"
    config_file.write_text("""[[maps]]\nname = "default"\n""")

    tegola_config.add_layer_to_tegola_config(
        layer_name="test1",
        table_name="test1",
        geom_type="point",
        config_path=config_file,
    )

    tegola_config.add_layer_to_tegola_config(
        layer_name="test2",
        table_name="test2",
        geom_type="LineString",
        config_path=config_file,
    )

    content = config_file.read_text()
    assert 'geometry_type = "Point"' in content
    assert 'geometry_type = "LineString"' in content


def test_add_layer_to_tegola_config_file_not_found() -> None:
    """Test that FileNotFoundError is raised for missing config file."""
    fake_path = pathlib.Path("/nonexistent/tegola-config.toml")

    with pytest.raises(FileNotFoundError):
        tegola_config.add_layer_to_tegola_config(
            layer_name="test",
            table_name="test",
            geom_type="Point",
            config_path=fake_path,
        )


def test_add_layer_to_tegola_config_no_maps_section(
    tmp_path: pathlib.Path,
) -> None:
    """Test that ValueError is raised when no [[maps]] section exists."""
    config_file = tmp_path / "tegola-config.toml"
    config_file.write_text(
        """[webserver]
port = ":8080"
"""
    )

    with pytest.raises(ValueError, match="No \\[\\[maps\\]\\] section"):
        tegola_config.add_layer_to_tegola_config(
            layer_name="test",
            table_name="test",
            geom_type="Point",
            config_path=config_file,
        )


def test_add_layer_to_tegola_config_sql_format(tmp_path: pathlib.Path) -> None:
    """Test that SQL query is formatted correctly."""
    config_file = tmp_path / "tegola-config.toml"
    config_file.write_text("""[[maps]]\nname = "default"\n""")

    tegola_config.add_layer_to_tegola_config(
        layer_name="test_table",
        table_name="test_table",
        geom_type="Point",
        config_path=config_file,
    )

    content = config_file.read_text()
    assert "FROM test_table" in content
    assert "gid" in content
    assert "geom" in content
