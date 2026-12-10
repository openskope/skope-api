"""Map a requested area onto a dataset's grid: its read window and its cells."""

import math
from typing import NamedTuple, Sequence

import numpy as np
import rasterio.windows
import shapely
from affine import Affine
from pyproj import CRS, Geod, Transformer
from rasterio.features import geometry_mask
from rasterio.windows import Window
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from app.exceptions import SelectedAreaOutOfBoundsError


class SpatialSelection(NamedTuple):
    """An area on a dataset's grid. Validation, masking and the area all use
    it, so they share one idea of where the grid ends."""

    shapes: list[BaseGeometry]  # in the dataset's CRS, clipped to the grid
    transform: Affine  # the grid's
    window: Window  # every cell the shapes' bounds reach
    point_cells: list[tuple[int, int]]  # (row, column) in the full grid

    @property
    def window_cells(self) -> int:
        """The cells extraction reads: the selected ones and any between them,
        so two points far apart read every cell in between."""
        return int(self.window.width * self.window.height)


def resolve_spatial_window(
    shapes: Sequence[BaseGeometry],
    transform: Sequence[float],
    dataset_crs: str,
    grid_shape: Sequence[int],
) -> SpatialSelection:
    """Project WGS84 request shapes onto the grid (`grid_shape` is rows,
    columns) and return them, clipped to it, with their read window.

    The part of an area off the grid neither widens the window nor counts
    toward the cells or the area. A point on the grid's outer edge stays; a
    polygon must share some area with the grid, so one that only touches its
    edge is dropped. Raise if nothing is left.
    """
    dataset_transform = Affine(*transform[:6])
    rows, cols = grid_shape
    grid = box(*rasterio.windows.bounds(Window(0, 0, cols, rows), dataset_transform))
    transformer = Transformer.from_crs("EPSG:4326", dataset_crs, always_xy=True)
    # One projection and one clip for all the shapes.
    projected = shapely.transform(
        list(shapes), transformer.transform, interleaved=False
    )
    # A MultiPolygon's parts may overlap or share an edge: each part is valid
    # alone (validate_polygons), but the whole isn't, and the clip needs it to
    # be. Their union covers the same ground.
    projected = [
        (
            unary_union(shapely.get_parts(shape))
            if isinstance(shape, MultiPolygon)
            else shape
        )
        for shape in projected
    ]
    clipped = []
    for source, overlap in zip(shapes, shapely.intersection(projected, grid)):
        if isinstance(source, Point):
            if not overlap.is_empty:
                clipped.append(overlap)
        else:
            parts = (
                overlap.geoms if isinstance(overlap, GeometryCollection) else (overlap,)
            )
            clipped.extend(
                part
                for part in parts
                if isinstance(part, (Polygon, MultiPolygon)) and part.area > 0
            )
    if not clipped:
        if all(isinstance(shape, Point) for shape in shapes):
            raise SelectedAreaOutOfBoundsError(
                "The selected point is outside this dataset's region."
            )
        raise SelectedAreaOutOfBoundsError(
            "The selected area is outside this dataset's region; "
            "choose an area that overlaps it."
        )
    exact = rasterio.windows.from_bounds(
        *shapely.total_bounds(clipped), transform=dataset_transform
    )
    # Every cell the bounds reach: floor the start and ceil the end, so no cell
    # whose center is inside the area falls outside the window. Then keep the
    # cells on the grid, and at least one, for an area on the grid's outer edge.
    col_start, col_end = _on_grid(exact.col_off, exact.width, cols)
    row_start, row_end = _on_grid(exact.row_off, exact.height, rows)

    # A point on an interior boundary belongs to the cell after it. Include
    # that cell even when the boundary is already the exclusive window end.
    inverse_transform = ~dataset_transform
    point_cells = []
    for shape in clipped:
        if isinstance(shape, Point):
            col, row = inverse_transform @ (shape.x, shape.y)
            col = min(max(math.floor(col), 0), cols - 1)
            row = min(max(math.floor(row), 0), rows - 1)
            point_cells.append((row, col))
            col_start, col_end = min(col_start, col), max(col_end, col + 1)
            row_start, row_end = min(row_start, row), max(row_end, row + 1)

    window = Window(col_start, row_start, col_end - col_start, row_end - row_start)
    return SpatialSelection(clipped, dataset_transform, window, point_cells)


def _on_grid(offset: float, length: float, size: int) -> tuple[int, int]:
    start = min(max(math.floor(offset), 0), size - 1)
    end = max(min(math.ceil(offset + length), size), start + 1)
    return start, end


def calculate_spatial_coverage(
    selection: SpatialSelection, dataset_crs: str
) -> tuple[np.ndarray, int, float]:
    """Return the selected-cell mask, cell count, and clipped area in square metres.

    A point selects the cell it is in, or the edge cell for a point on the
    grid's east or south edge, which no cell's half-open extent holds.
    Each disconnected polygon selects its cell centers, or the cells it
    touches if it contains no centers.
    """
    window = selection.window
    out_shape = (int(window.height), int(window.width))
    polygons = unary_union(
        [shape for shape in selection.shapes if not isinstance(shape, Point)]
    )

    mask = np.zeros(out_shape, dtype=bool)
    for polygon in shapely.get_parts(polygons):
        exact = rasterio.windows.from_bounds(
            *polygon.bounds, transform=selection.transform
        )
        col_start, col_end = _on_grid(
            exact.col_off - window.col_off, exact.width, out_shape[1]
        )
        row_start, row_end = _on_grid(
            exact.row_off - window.row_off, exact.height, out_shape[0]
        )
        component = mask[row_start:row_end, col_start:col_end]
        component_window = Window(
            window.col_off + col_start,
            window.row_off + row_start,
            component.shape[1],
            component.shape[0],
        )
        transform = rasterio.windows.transform(component_window, selection.transform)
        covered = geometry_mask(
            [polygon], transform=transform, invert=True, out_shape=component.shape
        )
        if not covered.any():
            covered = geometry_mask(
                [polygon],
                transform=transform,
                invert=True,
                out_shape=component.shape,
                all_touched=True,
            )
        component |= covered
    for row, col in selection.point_cells:
        mask[row - int(window.row_off), col - int(window.col_off)] = True
    n_cells = int(mask.sum())

    crs = CRS.from_string(dataset_crs)
    if crs.is_geographic:
        total_area = _lonlat_area(polygons, crs.get_geod())
    else:
        x_axis, y_axis = crs.axis_info[:2]
        square_metres_per_unit_area = (
            x_axis.unit_conversion_factor * y_axis.unit_conversion_factor
        )
        total_area = polygons.area * square_metres_per_unit_area

    return mask, n_cells, total_area


# Gauss-Legendre nodes and weights on [-1, 1]. Eight reach rounding error even
# on an edge that is 120° wide and climbs from the equator to 80°N.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)


def _lonlat_area(polygons: BaseGeometry, geod: Geod) -> float:
    """The area in square metres of polygons whose edges, like GeoJSON's and
    the grid's, are straight in longitude and latitude, not geodesics.

    The shoelace formula on the ellipsoid: each edge adds the strip between it
    and the equator, signed by its direction, so only the inside is left. A
    strip is the edge's span in longitude times the average, along the edge,
    of the area between the equator and each latitude per radian of longitude.
    Latitude changes steadily along the edge, and the average comes from the
    Gauss-Legendre nodes. The work grows with the vertices, not edge lengths.
    """
    e = math.sqrt(geod.es)

    def area_from_equator(phi: np.ndarray) -> np.ndarray:
        # Snyder's q(phi) times a^2 / 2, per radian of longitude.
        sin_phi = np.sin(phi)
        if e == 0:
            return geod.a**2 * sin_phi
        q = (1 - e**2) * (
            sin_phi / (1 - (e * sin_phi) ** 2) + np.arctanh(e * sin_phi) / e
        )
        return geod.a**2 / 2 * q

    def ring_area(ring: BaseGeometry) -> float:
        lon, lat = np.radians(shapely.get_coordinates(ring)).T
        middle, half = (lat[1:] + lat[:-1]) / 2, (lat[1:] - lat[:-1]) / 2
        along = area_from_equator(middle[:, None] + half[:, None] * _NODES)
        return abs(float(np.diff(lon) @ (along @ _WEIGHTS) / 2))

    return sum(
        ring_area(polygon.exterior) - sum(ring_area(ring) for ring in polygon.interiors)
        for polygon in shapely.get_parts(polygons)
    )
