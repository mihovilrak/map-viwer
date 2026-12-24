"""Geometry editing: load features, save an edit session, offset."""

from __future__ import annotations

import dataclasses
import itertools
from typing import Annotated, Any, Literal, Self

import fastapi
import pydantic
from fastapi.responses import JSONResponse

from app.api import deps
from app.api.layer_data import (
    CHANGE_RESPONSES,
    RESPONSES,
    Fid,
    http_errors,
    vector_layer,
)
from app.db.models import BBox
from app.schemas import LayerOut
from app.services import geometries

router = fastapi.APIRouter(prefix="/api/layers/{layer_id}/features", tags=["geometry"])
tools_router = fastapi.APIRouter(prefix="/api/geometry", tags=["geometry"])

_Number = Annotated[float, pydantic.Field(allow_inf_nan=False)]
_Position = Annotated[list[_Number], pydantic.Field(min_length=2, max_length=3)]
_Line = Annotated[list[_Position], pydantic.Field(min_length=2)]


def _closed(ring: list[_Position]) -> list[_Position]:
    if ring[0] != ring[-1]:
        raise ValueError("The ring is not closed")
    return ring


_Ring = Annotated[
    list[_Position], pydantic.Field(min_length=4), pydantic.AfterValidator(_closed)
]
_Rings = Annotated[list[_Ring], pydantic.Field(min_length=1)]


class PointGeometry(pydantic.BaseModel):
    """GeoJSON ``Point``."""

    type: Literal["Point"]
    coordinates: _Position


class LineStringGeometry(pydantic.BaseModel):
    """GeoJSON ``LineString``."""

    type: Literal["LineString"]
    coordinates: _Line


class PolygonGeometry(pydantic.BaseModel):
    """GeoJSON ``Polygon``."""

    type: Literal["Polygon"]
    coordinates: _Rings


class MultiPointGeometry(pydantic.BaseModel):
    """GeoJSON ``MultiPoint``."""

    type: Literal["MultiPoint"]
    coordinates: list[_Position] = pydantic.Field(min_length=1)


class MultiLineStringGeometry(pydantic.BaseModel):
    """GeoJSON ``MultiLineString``."""

    type: Literal["MultiLineString"]
    coordinates: list[_Line] = pydantic.Field(min_length=1)


class MultiPolygonGeometry(pydantic.BaseModel):
    """GeoJSON ``MultiPolygon``."""

    type: Literal["MultiPolygon"]
    coordinates: list[_Rings] = pydantic.Field(min_length=1)


GeometryModel = Annotated[
    PointGeometry
    | LineStringGeometry
    | PolygonGeometry
    | MultiPointGeometry
    | MultiLineStringGeometry
    | MultiPolygonGeometry,
    pydantic.Field(discriminator="type"),
]
"""A GeoJSON geometry with coordinates in EPSG:3857."""


class FeatureQuery(pydantic.BaseModel):
    """Which features to load: an extent (EPSG:3857) or feature ids."""

    bbox: tuple[_Number, _Number, _Number, _Number] | None = None
    fids: list[Fid] | None = None

    @pydantic.model_validator(mode="after")
    def _one_filter(self) -> Self:
        if (self.bbox is None) == (self.fids is None):
            raise ValueError("Give either bbox or fids")
        return self


class FeatureOut(pydantic.BaseModel):
    """A feature with its full geometry in EPSG:3857."""

    fid: int
    geometry: GeometryModel
    hash: str = pydantic.Field(description="Send it back when saving the feature")


class FeaturePage(pydantic.BaseModel):
    """Loaded features."""

    features: list[FeatureOut]
    truncated: bool = pydantic.Field(
        description="Too many features or vertices; none are returned"
    )


class AddedFeature(pydantic.BaseModel):
    """A new feature."""

    id: int = pydantic.Field(lt=0, ge=-(2**63), description="Temporary negative id")
    geometry: GeometryModel
    values: dict[str, str | None] = pydantic.Field(
        default_factory=dict, description="Attribute values as text, by field"
    )
    copy_from: Fid | None = pydantic.Field(
        default=None, description="Feature to copy the other attributes from"
    )


class UpdatedFeature(pydantic.BaseModel):
    """A feature with a changed geometry."""

    fid: Fid
    geometry: GeometryModel
    hash: str


class DeletedFeature(pydantic.BaseModel):
    """A feature to delete."""

    fid: Fid
    hash: str


class SaveFeatures(pydantic.BaseModel):
    """All changes of an edit session."""

    added: list[AddedFeature] = []
    updated: list[UpdatedFeature] = []
    deleted: list[DeletedFeature] = []
    overwrite: bool = pydantic.Field(
        default=False, description="Save over changes made by others"
    )
    allow_invalid: bool = pydantic.Field(
        default=False, description="Accept geometries that are not valid"
    )

    @pydantic.model_validator(mode="after")
    def _unique(self) -> Self:
        ids = [
            *(f.id for f in self.added),
            *(f.fid for f in itertools.chain(self.updated, self.deleted)),
        ]
        if len(set(ids)) != len(ids):
            raise ValueError("A feature is listed twice")
        return self


class SavedFeature(pydantic.BaseModel):
    """A feature that was added or updated."""

    id: int = pydantic.Field(description="Id used in the request")
    fid: int
    hash: str


class SaveResult(pydantic.BaseModel):
    """The layer after saving, and the ids and hashes of its new state."""

    layer: LayerOut
    saved: list[SavedFeature]


class SaveProblem(pydantic.BaseModel):
    """Why the changes were not saved; nothing was written."""

    detail: str
    reason: Literal["changed", "invalid", "rejected"] = pydantic.Field(
        description=(
            "`changed`: repeat with `overwrite` to save anyway; "
            "`invalid`: repeat with `allow_invalid`"
        )
    )
    ids: list[int] = pydantic.Field(description="The features concerned")


class OffsetRequest(pydantic.BaseModel):
    """A line or polygon to offset."""

    geometry: GeometryModel
    distance: _Number = pydantic.Field(
        description="EPSG:3857 units; positive is left of a line, or outwards"
    )
    join: geometries.JoinStyle = "round"


def _check_limit(count: int, limit: int) -> None:
    if count > limit:
        raise fastapi.HTTPException(
            status_code=400, detail=f"At most {limit} features at once"
        )


@router.post(
    "/query",
    response_model=FeaturePage,
    responses=RESPONSES,
)
def query_features(
    layer_id: str,
    body: FeatureQuery,
    repo: deps.RepoDep,
    pool: deps.PoolDep,
    settings: deps.SettingsDep,
) -> fastapi.Response:
    """Return the full geometries of features, for editing and snapping.

    If there are more than ``MAX_EDIT_FEATURES``, none are returned and
    ``truncated`` is set.
    """
    _, table = vector_layer(repo, layer_id)
    limit = settings.max_edit_features
    bbox: BBox | None = body.bbox
    _check_limit(len(body.fids or ()), limit)
    with http_errors():
        features = geometries.query_features(
            pool, table, limit=limit, bbox=bbox, fids=body.fids or ()
        )
    # PostGIS already wrote the geometries as JSON; parsing them again would
    # take most of the time.
    parts = ",".join(
        f'{{"fid":{f.fid},"hash":"{f.hash}","geometry":{f.geometry}}}'
        for f in features or ()
    )
    truncated = "true" if features is None else "false"
    return fastapi.Response(
        f'{{"features":[{parts}],"truncated":{truncated}}}',
        media_type="application/json",
    )


@router.post(
    "/save",
    response_model=SaveResult,
    responses={
        **CHANGE_RESPONSES,
        400: {"model": SaveProblem},
        409: {"model": SaveProblem},
    },
)
def save_features(
    layer_id: str,
    body: SaveFeatures,
    repo: deps.RepoDep,
    pool: deps.PoolDep,
    settings: deps.SettingsDep,
) -> SaveResult | JSONResponse:
    """Save an edit session in one transaction: everything, or nothing."""
    layer, table = vector_layer(repo, layer_id)
    _check_limit(
        len(body.added) + len(body.updated) + len(body.deleted),
        settings.max_edit_features,
    )
    with http_errors():
        try:
            version, bbox, saved = geometries.save_features(
                pool,
                layer_id,
                table,
                added=[
                    geometries.NewFeature(
                        f.id, f.geometry.model_dump(), f.values, f.copy_from
                    )
                    for f in body.added
                ],
                updated={
                    f.fid: (f.geometry.model_dump(), f.hash) for f in body.updated
                },
                deleted={f.fid: f.hash for f in body.deleted},
                overwrite=body.overwrite,
                allow_invalid=body.allow_invalid,
            )
        except geometries.FeatureError as exc:
            return _problem(exc)
    return SaveResult(
        layer=LayerOut.from_metadata(
            dataclasses.replace(layer, data_version=version, bbox=bbox)
        ),
        saved=[SavedFeature(id=s.id, fid=s.fid, hash=s.hash) for s in saved],
    )


def _problem(exc: geometries.FeatureError) -> JSONResponse:
    """Return the features that prevent saving, next to the usual detail."""
    status, reason = 400, "rejected"
    if isinstance(exc, geometries.FeaturesChangedError):
        status, reason = 409, "changed"
    elif isinstance(exc, geometries.InvalidGeometryError):
        reason = "invalid"
    return JSONResponse(
        {"detail": str(exc), "reason": reason, "ids": exc.ids}, status_code=status
    )


@tools_router.post("/offset", responses={400: {}})
def offset(body: OffsetRequest, pool: deps.PoolDep) -> dict[str, Any]:
    """Offset lines to one side, or grow and shrink polygons.

    Nothing is stored; the answer is a GeoJSON geometry in EPSG:3857.
    """
    with http_errors():
        return geometries.offset(
            pool, body.geometry.model_dump(), body.distance, body.join
        )
