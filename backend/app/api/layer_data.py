"""Helpers shared by the routers that work on the data of vector layers."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Generator
from typing import Annotated, Any

import fastapi
import pydantic

from app.db.database import LayerRepository
from app.db.models import LayerMetadata
from app.schemas import LayerOut
from app.services import layer_tables
from app.services.expressions import ExpressionError

RESPONSES: dict[int | str, dict[str, Any]] = {400: {}, 404: {}}
CHANGE_RESPONSES: dict[int | str, dict[str, Any]] = {**RESPONSES, 409: {}}

Fid = Annotated[int, pydantic.Field(ge=-(2**63), lt=2**63)]


def vector_layer(repo: LayerRepository, layer_id: str) -> tuple[LayerMetadata, str]:
    """Return a vector layer and its table name, or raise 400/404."""
    layer = repo.get(layer_id)
    if layer is None:
        raise fastapi.HTTPException(status_code=404, detail="Layer not found")
    if layer.provider != "postgis":
        raise fastapi.HTTPException(
            status_code=400, detail="Only available for vector layers"
        )
    if not layer.table_name:
        raise fastapi.HTTPException(status_code=404, detail="Layer data not found")
    return layer, layer.table_name


@contextlib.contextmanager
def http_errors() -> Generator[None]:
    """Turn errors meant for the user into 400, 404 and 409 responses."""
    try:
        yield
    except layer_tables.LayerDataNotFoundError as exc:
        raise fastapi.HTTPException(status_code=404, detail=str(exc)) from None
    except layer_tables.ConflictError as exc:
        raise fastapi.HTTPException(status_code=409, detail=str(exc)) from None
    except (layer_tables.AttributeTableError, ExpressionError) as exc:
        raise fastapi.HTTPException(status_code=400, detail=str(exc)) from None


def changed(layer: LayerMetadata, version: int) -> LayerOut:
    """Return a layer with its new data version."""
    return LayerOut.from_metadata(dataclasses.replace(layer, data_version=version))
