import datetime as dt

import pytest

from app.db.models import LayerMetadata
from app.schemas import LayerOut
from app.utils.geo import MAX_LAT, bbox_to_lonlat, mercator_to_lonlat


def test_layer_metadata_defaults() -> None:
    layer = LayerMetadata(id="a", name="A", source="a.tif", provider="cog")
    assert layer.bbox is None
    assert layer.created_at.tzinfo is dt.UTC


def test_mercator_origin() -> None:
    assert mercator_to_lonlat(0, 0) == pytest.approx((0, 0))


def test_mercator_known_point() -> None:
    lon, lat = mercator_to_lonlat(1113194.9079327357, 1118889.9748579597)
    assert lon == pytest.approx(10)
    assert lat == pytest.approx(10)


def test_mercator_world_is_clamped() -> None:
    w, s, e, n = bbox_to_lonlat((-2.1e7, -2.1e7, 2.1e7, 2.1e7))
    assert (w, e) == (-180, 180)
    assert (s, n) == pytest.approx((-MAX_LAT, MAX_LAT))


def test_layer_out_hides_internal_fields(make_layer) -> None:
    out = LayerOut.from_metadata(make_layer(local_path="/secret/x.tif"))
    data = out.model_dump()
    assert "table_name" not in data
    assert "local_path" not in data
    assert data["bbox_lonlat"][0] == pytest.approx(-180)


def test_layer_out_without_bbox(make_layer) -> None:
    out = LayerOut.from_metadata(make_layer(bbox=None))
    assert out.bbox is None
    assert out.bbox_lonlat is None
