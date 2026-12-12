import math
from typing import Annotated, Union

from pydantic import ConfigDict, Field
from geojson_pydantic import Feature, FeatureCollection, MultiPolygon, Point, Polygon
from shapely import geometry as geom, get_parts
from shapely.validation import explain_validity

from app.exceptions import SelectedAreaPolygonIsNotValid

# The geometries a selected area may hold, bare or in a Feature: the ones the
# app draws and imports. The `type` tag picks the model, so a wrong shape gets
# one error naming it, not one per model tried.
AreaGeometry = Annotated[
    Union[Point, Polygon, MultiPolygon], Field(discriminator="type")
]


def _position_groups(geometry):
    """Yield a point as a singleton, or each polygon ring as stored in GeoJSON."""
    if geometry.type == "Point":
        yield (geometry.coordinates,)
        return

    polygons = (
        geometry.coordinates
        if geometry.type == "MultiPolygon"
        else (geometry.coordinates,)
    )
    if not polygons:
        raise ValueError("Each polygon of the selected area needs at least one ring.")
    for rings in polygons:
        if not rings:
            raise ValueError(
                "Each polygon of the selected area needs at least one ring."
            )
        yield from rings


class SkopeGeometry:
    @property
    def geometries(self) -> list:
        """The GeoJSON geometries the area holds."""
        return [self]

    @property
    def shapes(self) -> list[geom.base.BaseGeometry]:
        """Converts the GeoJSON Pydantic model into a list of Shapely geometries."""
        return [geom.shape(geometry) for geometry in self.geometries]

    def validate_coordinates(self, max_shapes: int, max_coordinates: int) -> None:
        """Check the request limits and positions before constructing Shapely shapes."""
        geometries = self.geometries
        if len(geometries) > max_shapes:
            raise ValueError(
                f"Selected area has {len(geometries)} shapes; maximum is {max_shapes}."
            )

        count = 0
        for geometry in geometries:
            for positions in _position_groups(geometry):
                count += len(positions)
                if count > max_coordinates:
                    raise ValueError(
                        f"Selected area exceeds the maximum of {max_coordinates} coordinates."
                    )
                if not positions:
                    raise ValueError("A polygon ring cannot be empty.")
                dimensions = len(positions[0])
                for position in positions:
                    if len(position) != dimensions:
                        raise ValueError(
                            "Positions within a ring must have the same dimension."
                        )
                    if not all(math.isfinite(value) for value in position) or not (
                        -180 <= position[0] <= 180 and -90 <= position[1] <= 90
                    ):
                        raise ValueError(
                            "Selected area coordinates must be finite, with longitude "
                            "-180 to 180 and latitude -90 to 90."
                        )

    def validate_polygons(self) -> None:
        """Raise if a polygon in the area is invalid. Each polygon of a
        MultiPolygon is checked alone, as it would be in its own Feature: the
        cells and the area come from the union of all of them, so parts may
        overlap or share an edge. Whether the area overlaps the dataset is
        checked on its grid, by `resolve_spatial_window`."""
        for polygon in get_parts(self.shapes):
            if not polygon.is_valid:
                raise SelectedAreaPolygonIsNotValid(
                    "The selected area is not a valid polygon "
                    f"({explain_validity(polygon).lower()}): an outline must not "
                    "cross itself. Redraw it or fix the file."
                )

            # Check each polygon before projection or clipping. Separate pieces
            # on opposite sides of the dateline can have full-width joint bounds.
            if isinstance(polygon, geom.Polygon):
                west, _, east, _ = polygon.bounds
                if east - west >= 360:
                    raise SelectedAreaPolygonIsNotValid(
                        "A polygon ring spans 360 degrees of longitude. "
                        "For a narrow area crossing the dateline, split the "
                        "polygon at the dateline and submit the separate parts."
                    )


class SkopePointModel(Point, SkopeGeometry):
    model_config = ConfigDict(
        json_schema_extra={"example": {"type": "Point", "coordinates": [-120, 42.5]}}
    )


class SkopePolygonModel(Polygon, SkopeGeometry):
    pass


class SkopeMultiPolygonModel(MultiPolygon, SkopeGeometry):
    pass


class SkopeFeatureModel(Feature[AreaGeometry, dict | None], SkopeGeometry):
    geometry: AreaGeometry  # a selected area needs a shape: not null

    @property
    def geometries(self) -> list:
        return [self.geometry]


class SkopeFeatureCollectionModel(FeatureCollection[SkopeFeatureModel], SkopeGeometry):
    features: list[SkopeFeatureModel] = Field(min_length=1)  # an area needs a shape

    @property
    def geometries(self) -> list:
        return [feature.geometry for feature in self.features]
