"""Unit tests for app.services.tiles_postgis tile SQL generation.

This module tests the build_mvt_sql function, validating:
    - Correct inclusion of the requested PostGIS layer (table) name.
    - Proper usage of PostGIS MVT (Mapbox Vector Tile) SQL functions.
    - Reliance on parameterized query placeholders to prevent SQL injection.
    - Safe identifier quoting using psycopg2.extensions.quote_ident().
    - Contract that SQL differs for different input layer names.

These tests ensure the tile SQL builder fulfills project requirements for
secure, deterministic, API-compliant generation of MVT SQL for tile endpoints.

See Also:
    - backend/app/services/tiles_postgis.py for implementation.
"""

from __future__ import annotations

from unittest import mock

import psycopg2.extensions

from app.services import tiles_postgis


def test_build_mvt_sql_contains_layer_name() -> None:
    """Test that generated SQL contains the quoted layer name."""
    mock_conn = mock.Mock(spec=psycopg2.extensions.connection)
    mock_conn.get_dsn_parameters.return_value = {}
    with mock.patch(
        "psycopg2.extensions.quote_ident",
        return_value='"cities"',
    ):
        sql = tiles_postgis.build_mvt_sql("cities", mock_conn)
        assert '"cities"' in sql
        assert 'FROM "cities"' in sql


def test_build_mvt_sql_contains_mvt_functions() -> None:
    """Test that generated SQL uses PostGIS MVT functions."""
    mock_conn = mock.Mock(spec=psycopg2.extensions.connection)
    mock_conn.get_dsn_parameters.return_value = {}
    with mock.patch(
        "psycopg2.extensions.quote_ident",
        return_value='"test_layer"',
    ):
        sql = tiles_postgis.build_mvt_sql("test_layer", mock_conn)
        assert "ST_AsMVT" in sql
        assert "ST_AsMVTGeom" in sql
        assert "ST_TileEnvelope" in sql


def test_build_mvt_sql_uses_parameters() -> None:
    """Test that generated SQL uses parameterized queries."""
    mock_conn = mock.Mock(spec=psycopg2.extensions.connection)
    mock_conn.get_dsn_parameters.return_value = {}
    with mock.patch(
        "psycopg2.extensions.quote_ident",
        return_value='"layer"',
    ):
        sql = tiles_postgis.build_mvt_sql("layer", mock_conn)
        assert "$1" in sql or "$2" in sql or "$3" in sql


def test_build_mvt_sql_different_layers() -> None:
    """Test that different layer names produce different SQL."""
    mock_conn = mock.Mock(spec=psycopg2.extensions.connection)
    mock_conn.get_dsn_parameters.return_value = {}
    with mock.patch(
        "psycopg2.extensions.quote_ident",
        side_effect=lambda name, conn: f'"{name}"',
    ):
        sql1 = tiles_postgis.build_mvt_sql("cities", mock_conn)
        sql2 = tiles_postgis.build_mvt_sql("rivers", mock_conn)
        assert sql1 != sql2
        assert '"cities"' in sql1
        assert '"rivers"' in sql2


def test_build_mvt_sql_uses_quote_ident() -> None:
    """Test that quote_ident is called for safe identifier quoting."""
    mock_conn = mock.Mock(spec=psycopg2.extensions.connection)
    mock_conn.get_dsn_parameters.return_value = {}
    with mock.patch(
        "psycopg2.extensions.quote_ident",
        return_value='"safe_name"',
    ) as mock_quote:
        tiles_postgis.build_mvt_sql("layer_name", mock_conn)
        mock_quote.assert_called_once_with("layer_name", mock_conn)
