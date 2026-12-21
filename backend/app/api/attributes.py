"""Attribute table of vector layers."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Generator, Sequence
from typing import Annotated, Any

import fastapi
import pydantic

from app.api import deps
from app.db.database import LayerRepository
from app.db.models import LayerMetadata
from app.schemas import BBoxOut, LayerOut
from app.services import attributes
from app.services.attributes import FieldType
from app.services.expressions import ExpressionError, ValueType

router = fastapi.APIRouter(prefix="/api/layers/{layer_id}", tags=["attributes"])

_RESPONSES: dict[int | str, dict[str, Any]] = {400: {}, 404: {}}
_CHANGE_RESPONSES: dict[int | str, dict[str, Any]] = {**_RESPONSES, 409: {}}

Fid = Annotated[int, pydantic.Field(ge=-(2**63), lt=2**63)]


class FieldOut(pydantic.BaseModel):
    """An attribute field."""

    name: str
    type: str = pydantic.Field(description="PostgreSQL type")
    kind: ValueType = pydantic.Field(description="Type in expressions")


class RowsIn(pydantic.BaseModel):
    """Which rows to return."""

    filter: str | None = None
    sort: str | None = None
    descending: bool = False
    selected: list[Fid] = []
    only_selected: bool = False
    selected_first: bool = False
    offset: int = pydantic.Field(default=0, ge=0, lt=2**63)
    limit: int = pydantic.Field(default=100, ge=1)


class RowOut(pydantic.BaseModel):
    """One feature; ``values`` follow the order of ``fields``."""

    fid: int
    values: list[Any]


class RowsOut(pydantic.BaseModel):
    """One page of the attribute table."""

    total: int = pydantic.Field(description="Features in the layer")
    matched: int = pydantic.Field(description="Rows on all pages of this query")
    fields: list[FieldOut]
    rows: list[RowOut]


class SelectIn(pydantic.BaseModel):
    """Conditions for a selection; both must match if both are given."""

    expression: str | None = None
    filter: str | None = None
    invert: list[Fid] | None = pydantic.Field(
        default=None,
        description="Current selection, returned with every match flipped",
    )


class FidsIn(pydantic.BaseModel):
    """Feature ids."""

    fids: list[Fid]


class FidsOut(pydantic.BaseModel):
    """Feature ids in ascending order."""

    fids: list[int]


class FieldIn(pydantic.BaseModel):
    """A field to add."""

    name: str
    type: FieldType


class FieldNamesIn(pydantic.BaseModel):
    """Fields to delete."""

    names: list[str] = pydantic.Field(min_length=1)


class CalculateIn(pydantic.BaseModel):
    """A field calculation."""

    field: str
    expression: str
    new_type: FieldType | None = pydantic.Field(
        default=None, description="Create the field with this type"
    )
    fids: list[Fid] | None = pydantic.Field(
        default=None, description="Features to update; all if omitted"
    )
    preview: bool = pydantic.Field(
        default=False, description="Only evaluate the first feature, write nothing"
    )


class CalculateOut(pydantic.BaseModel):
    """Result of a calculation or of its preview."""

    layer: LayerOut
    updated: int = 0
    preview_fid: int | None = None
    preview_value: Any = None


def _vector_layer(repo: LayerRepository, layer_id: str) -> tuple[LayerMetadata, str]:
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
def _http_errors() -> Generator[None]:
    try:
        yield
    except attributes.LayerDataNotFoundError as exc:
        raise fastapi.HTTPException(status_code=404, detail=str(exc)) from None
    except attributes.ConflictError as exc:
        raise fastapi.HTTPException(status_code=409, detail=str(exc)) from None
    except (attributes.AttributeTableError, ExpressionError) as exc:
        raise fastapi.HTTPException(status_code=400, detail=str(exc)) from None


def _check_selection(settings: deps.SettingsDep, fids: Sequence[int] | None) -> None:
    limit = settings.max_selected_features
    if fids is not None and len(fids) > limit:
        raise fastapi.HTTPException(
            status_code=400, detail=f"At most {limit:,} features can be selected"
        )


def _changed(layer: LayerMetadata, version: int) -> LayerOut:
    return LayerOut.from_metadata(dataclasses.replace(layer, data_version=version))


@router.get("/fields", responses=_RESPONSES)
def list_fields(
    layer_id: str, repo: deps.RepoDep, pool: deps.PoolDep
) -> list[FieldOut]:
    """List the attribute fields, without feature id and geometry."""
    _, table = _vector_layer(repo, layer_id)
    with _http_errors():
        fields = attributes.list_fields(pool, table)
    return [FieldOut(**dataclasses.asdict(f)) for f in fields]


@router.post("/rows", responses=_RESPONSES)
def query_rows(
    layer_id: str,
    body: RowsIn,
    repo: deps.RepoDep,
    pool: deps.PoolDep,
    settings: deps.SettingsDep,
) -> RowsOut:
    """Return one page of the attribute table, filtered and sorted."""
    _, table = _vector_layer(repo, layer_id)
    _check_selection(settings, body.selected)
    if body.limit > settings.max_table_page_size:
        raise fastapi.HTTPException(
            status_code=400,
            detail=f"At most {settings.max_table_page_size} rows per request",
        )
    with _http_errors():
        page = attributes.query_rows(
            pool, table, attributes.RowQuery(**body.model_dump())
        )
    return RowsOut(
        total=page.total,
        matched=page.matched,
        fields=[FieldOut(**dataclasses.asdict(f)) for f in page.fields],
        rows=[RowOut(fid=fid, values=values) for fid, values in page.rows],
    )


@router.post("/select", responses=_RESPONSES)
def select_features(
    layer_id: str,
    body: SelectIn,
    repo: deps.RepoDep,
    pool: deps.PoolDep,
    settings: deps.SettingsDep,
) -> FidsOut:
    """Return the ids of all features that match the conditions."""
    _, table = _vector_layer(repo, layer_id)
    _check_selection(settings, body.invert)
    with _http_errors():
        fids = attributes.select_fids(
            pool,
            table,
            limit=settings.max_selected_features,
            expression=body.expression,
            filter=body.filter,
            invert=body.invert,
        )
    return FidsOut(fids=fids)


@router.post("/selection/bbox", responses=_RESPONSES)
def selection_bbox(
    layer_id: str,
    body: FidsIn,
    repo: deps.RepoDep,
    pool: deps.PoolDep,
    settings: deps.SettingsDep,
) -> BBoxOut:
    """Return the extent of some features in EPSG:3857 and EPSG:4326."""
    layer, table = _vector_layer(repo, layer_id)
    _check_selection(settings, body.fids)
    with _http_errors():
        bbox = attributes.selection_bbox(pool, table, body.fids)
    out = LayerOut.from_metadata(dataclasses.replace(layer, bbox=bbox))
    return BBoxOut(bbox=out.bbox, bbox_lonlat=out.bbox_lonlat)


@router.post("/fields", responses=_CHANGE_RESPONSES)
def add_field(
    layer_id: str, body: FieldIn, repo: deps.RepoDep, pool: deps.PoolDep
) -> LayerOut:
    """Add an empty field."""
    layer, table = _vector_layer(repo, layer_id)
    with _http_errors():
        version = attributes.add_field(pool, layer.id, table, body.name, body.type)
    return _changed(layer, version)


@router.post("/fields/delete", responses=_CHANGE_RESPONSES)
def delete_fields(
    layer_id: str, body: FieldNamesIn, repo: deps.RepoDep, pool: deps.PoolDep
) -> LayerOut:
    """Delete fields and their values permanently."""
    layer, table = _vector_layer(repo, layer_id)
    with _http_errors():
        version = attributes.delete_fields(pool, layer.id, table, body.names)
    return _changed(layer, version)


@router.post("/calculate", responses=_CHANGE_RESPONSES)
def calculate(
    layer_id: str,
    body: CalculateIn,
    repo: deps.RepoDep,
    pool: deps.PoolDep,
    settings: deps.SettingsDep,
) -> CalculateOut:
    """Write an expression's result to a new or existing field, or preview it."""
    layer, table = _vector_layer(repo, layer_id)
    _check_selection(settings, body.fids)
    with _http_errors():
        if body.preview:
            fid, value = attributes.preview(
                pool,
                table,
                field=body.field,
                expression=body.expression,
                new_type=body.new_type,
                fids=body.fids,
            )
            return CalculateOut(
                layer=LayerOut.from_metadata(layer),
                preview_fid=fid,
                preview_value=value,
            )
        version, updated = attributes.calculate(
            pool,
            layer.id,
            table,
            field=body.field,
            expression=body.expression,
            new_type=body.new_type,
            fids=body.fids,
        )
    return CalculateOut(layer=_changed(layer, version), updated=updated)
