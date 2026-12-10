import numpy as np
import pytest
from pyproj import Geod, Transformer
import shapely
from shapely import contains_xy, segmentize
from shapely.ops import unary_union
from shapely.geometry import MultiPolygon, Point, Polygon, box, mapping, shape

from app.core.spatial import calculate_spatial_coverage, resolve_spatial_window
from app.exceptions import SelectedAreaOutOfBoundsError
from app.schemas.geometry import (
    SkopeFeatureModel,
    SkopeFeatureCollectionModel,
    SkopeMultiPolygonModel,
    SkopePointModel,
    SkopePolygonModel,
)

LARGE_GRID = (2000, 2000)  # rows, columns: holds every area below
FINE = [0.00833, 0.0, -115.0, 0.0, -0.00833, 43.0]

# ---------------------------------------------------------------------------
# The read window's size


def test_window_cells_geographic():
    # 1° × 1° box, 0.00833° pixels, EPSG:4326
    selection = resolve_spatial_window(
        [box(-110.0, 37.0, -109.0, 38.0)], FINE, "EPSG:4326", LARGE_GRID
    )
    # The bounds span columns and rows 600.24 .. 720.29: cells 600 .. 720.
    assert selection.window_cells == 121 * 121


def test_window_cells_projected_uses_exact_crs_transform():
    transform = [800.0, 0.0, 200000.0, 0.0, -800.0, 4800000.0]
    selection = resolve_spatial_window(
        [box(-110.0, 37.0, -109.0, 38.0)], transform, "EPSG:32612", LARGE_GRID
    )

    # The precise UTM footprint differs from the former square
    # meters-per-degree approximation.
    assert selection.window_cells == 114 * 141


def test_a_sub_pixel_area_reads_one_cell():
    # Inside the cell at column 600, row 720.
    selection = resolve_spatial_window(
        [box(-110.0, 36.996, -109.999, 36.997)], FINE, "EPSG:4326", LARGE_GRID
    )
    assert selection.window_cells == 1


# ---------------------------------------------------------------------------
# Areas on the grid's edges and beyond them: window, mask, cells and area

# A 10 x 10 grid of 1-degree cells spanning x 0 .. 10 and y 0 .. 10.
GRID = [1.0, 0.0, 0.0, 0.0, -1.0, 10.0]
GRID_SHAPE = (10, 10)


def _select(shapes, grid=GRID, grid_shape=GRID_SHAPE):
    """The window, mask, cell count and area extraction uses for `shapes`."""
    selection = resolve_spatial_window(shapes, grid, "EPSG:4326", grid_shape)
    mask, n_cells, area = calculate_spatial_coverage(selection, "EPSG:4326")
    return selection.window, mask, n_cells, area


def _geodesic_area(shape, step=1e-4):
    """The area with edges straight in longitude and latitude: the geodesic
    area once the edges are short enough to follow them (1e-4°: to ~1e-13,
    1e-3°: to ~1e-11)."""
    area, _ = Geod(ellps="WGS84").geometry_area_perimeter(segmentize(shape, step))
    return abs(area)


@pytest.mark.parametrize(
    "crs, west, north, cell_size, expected_m2",
    [
        ("EPSG:2263", 1_000_000, 200_000, 10, 100 * (1200 / 3937) ** 2),
        ("EPSG:32618", 585_000, 4_510_000, 10, 100),
        ("EPSG:4326", -74, 41, 0.01, _geodesic_area(box(-74, 40.99, -73.99, 41))),
    ],
    ids=["us-survey-feet", "metres", "geographic"],
)
def test_clipped_area_is_in_square_metres(crs, west, north, cell_size, expected_m2):
    # The WGS84 request encloses the entire one-cell grid in each CRS.
    transform = [cell_size, 0, west, 0, -cell_size, north]
    selection = resolve_spatial_window([box(-75, 39, -72, 42)], transform, crs, (1, 1))

    mask, n_cells, area = calculate_spatial_coverage(selection, crs)

    assert mask.tolist() == [[True]]
    assert n_cells == 1
    assert area == pytest.approx(expected_m2, rel=1e-9)


def _offsets(window):
    return (window.col_off, window.row_off, window.width, window.height)


@pytest.mark.parametrize(
    "points, expected_window, expected_cells",
    [
        ([Point(0.5, 5.5), Point(2.0, 5.5)], (0, 4, 3, 1), {(4, 0), (4, 2)}),
        ([Point(5.5, 9.5), Point(5.5, 8.0)], (5, 0, 1, 3), {(0, 5), (2, 5)}),
    ],
    ids=["column-boundary", "row-boundary"],
)
def test_points_select_the_same_cells_alone_and_together(
    points, expected_window, expected_cells
):
    def selected_cells(window, mask):
        return {
            (window.row_off + row, window.col_off + col)
            for row, col in np.argwhere(mask)
        }

    singles = set()
    for point in points:
        window, mask, _, _ = _select([point])
        singles.update(selected_cells(window, mask))
    window, mask, n_cells, area = _select(points)

    assert _offsets(window) == expected_window
    assert selected_cells(window, mask) == expected_cells
    assert singles == expected_cells
    assert n_cells == 2
    assert area == 0


def test_window_keeps_the_cells_on_the_grid():
    # x 5 .. 15 and y -3 .. 4: the grid holds columns 5 .. 9 and rows 6 .. 9.
    selection = resolve_spatial_window(
        [box(5.0, -3.0, 15.0, 4.0)], GRID, "EPSG:4326", GRID_SHAPE
    )

    assert _offsets(selection.window) == (5, 6, 5, 4)
    assert selection.window_cells == 20


def test_coverage_counts_only_the_overlap():
    # x 5 .. 15 and y 2 .. 4: cell centers inside are columns 5 .. 9, rows 6 .. 7.
    _, mask, n_cells, area = _select([box(5.0, 2.0, 15.0, 4.0)])

    assert n_cells == 10 and mask.sum() == 10
    assert area == pytest.approx(_geodesic_area(box(5.0, 2.0, 10.0, 4.0)), rel=1e-9)


def test_disconnected_polygons_keep_their_cells_in_both_request_formats():
    tiny = box(0.9, 9.1, 1.1, 9.2)  # touches two cells without covering a center
    large = box(5.0, 4.0, 6.0, 5.0)
    features = SkopeFeatureCollectionModel(
        type="FeatureCollection",
        features=[
            {"type": "Feature", "geometry": mapping(part), "properties": {}}
            for part in (tiny, large)
        ],
    )
    multipart = SkopeMultiPolygonModel(**mapping(MultiPolygon([tiny, large])))
    expected_mask = np.zeros((6, 6), dtype=bool)
    expected_mask[0, :2] = True
    expected_mask[5, 5] = True
    expected_area = _geodesic_area(tiny) + _geodesic_area(large)

    for geometry in (features, multipart):
        window, mask, n_cells, area = _select(geometry.shapes)

        assert _offsets(window) == (0, 0, 6, 6)
        np.testing.assert_array_equal(mask, expected_mask)
        assert n_cells == 3
        assert area == pytest.approx(expected_area, rel=1e-9)


def test_joined_polygons_use_cell_centers_as_one_component():
    extension = box(0.9, 9.1, 1.1, 9.2)
    centered = box(1.0, 9.0, 2.0, 10.0)

    window, mask, n_cells, _ = _select([extension, centered])

    assert _offsets(window) == (0, 0, 2, 1)
    np.testing.assert_array_equal(mask, [[False, True]])
    assert n_cells == 1


@pytest.mark.parametrize(
    "x, y, col, row",
    [
        (0.0, 5.5, 0, 4),  # west
        (10.0, 5.5, 9, 4),  # east
        (5.5, 10.0, 5, 0),  # north
        (5.5, 0.0, 5, 9),  # south
        (10.0, 0.0, 9, 9),  # south-east corner
    ],
)
def test_a_point_on_the_outer_edge_selects_the_edge_cell(x, y, col, row):
    window, mask, n_cells, area = _select([Point(x, y)])

    assert _offsets(window) == (col, row, 1, 1)
    assert n_cells == 1 and mask.all()
    assert area == 0


def test_a_shape_off_the_grid_does_not_widen_the_window():
    # A one-cell box in the north-west corner, and one far off the grid.
    on_grid = box(0.2, 9.2, 0.8, 9.8)
    off_grid = box(30.0, -30.0, 40.0, -20.0)

    window, mask, n_cells, area = _select([on_grid, off_grid])

    assert _offsets(window) == (0, 0, 1, 1)
    assert n_cells == 1 and mask.all()
    assert area == pytest.approx(_geodesic_area(on_grid), rel=1e-9)


def test_a_polygon_touching_only_the_edge_is_dropped():
    # The second box shares only the grid's east edge: it has no cells.
    inside = box(0.2, 9.2, 0.8, 9.8)
    touching = box(10.0, 0.0, 11.0, 10.0)

    window, _, n_cells, _ = _select([inside, touching])

    assert _offsets(window) == (0, 0, 1, 1)
    assert n_cells == 1


@pytest.mark.parametrize("combine_parts", [False, True], ids=["separate", "multipart"])
def test_polygon_contacts_leave_a_valid_selection_unchanged(combine_parts):
    inside = box(0.2, 9.2, 0.8, 9.8)
    corner = box(10.0, -1.0, 11.0, 0.0)
    edge = box(10.0, 3.0, 11.0, 4.0)
    shapes = (
        [MultiPolygon([inside, corner, edge])] if combine_parts else [inside, corner]
    )

    expected_window, expected_mask, expected_count, expected_area = _select([inside])
    window, mask, n_cells, area = _select(shapes)

    assert window == expected_window
    np.testing.assert_array_equal(mask, expected_mask)
    assert n_cells == expected_count
    assert area == pytest.approx(expected_area, rel=1e-12)  # ring order may differ


@pytest.mark.parametrize(
    "second",
    [box(3.0, 1.0, 5.0, 3.0), box(2.0, 2.0, 4.0, 4.0)],
    ids=["edge", "overlap"],
)
def test_multipolygon_parts_may_share_an_edge_or_overlap(second):
    # Valid part by part, not as a whole: the parts are merged before the clip,
    # so they select the same cells and area as the same parts in Features.
    parts = [box(1.0, 1.0, 3.0, 3.0), second]

    window, mask, n_cells, area = _select([MultiPolygon(parts)])
    expected = _select(parts)

    assert window == expected[0]
    np.testing.assert_array_equal(mask, expected[1])
    assert n_cells == expected[2]
    assert area == pytest.approx(expected[3], rel=1e-12)
    assert area == pytest.approx(_geodesic_area(unary_union(parts)), rel=1e-9)


def test_the_area_does_not_depend_on_where_the_vertices_fall():
    # The same square, with extra vertices on two of its edges.
    square = box(1.0, 1.0, 4.0, 4.0)
    split = Polygon([(1, 1), (2.37, 1), (4, 1), (4, 2.9), (4, 4), (1, 4)])

    assert _select([split])[3] == pytest.approx(_select([square])[3], rel=1e-12)
    assert _select([square])[3] == pytest.approx(_geodesic_area(square), rel=1e-9)


def _comb(teeth, west, east, south, north):
    """A spine on the west with `teeth` long east-west teeth: few vertices,
    long edges along parallels."""
    edges = np.linspace(south, north, 2 * teeth)
    ring = [(west - 1, south)]
    for bottom, top in zip(edges[::2], edges[1::2]):
        ring += [(west, bottom), (east, bottom), (east, top), (west, top)]
    return Polygon(ring + [(west - 1, north)])


def _equal_area(shape):
    """The area of a shape whose edges run along meridians and parallels:
    they stay straight on a cylindrical equal-area projection of WGS84."""
    to_cylinder = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    return shapely.transform(shape, to_cylinder.transform, interleaved=False).area


# Half-degree cells spanning x -170 .. -50 and y 0 .. 85: a coarse grid lets a
# small window hold edges thousands of kilometres long.
COARSE = [0.5, 0.0, -170.0, 0.0, -0.5, 85.0]
COARSE_SHAPE = (170, 240)


COMB = _comb(2_500, west=-165, east=-55, south=15, north=70)
SLANTED = Polygon([(-170, 0), (-50, 80), (-50, 0)])


@pytest.mark.parametrize(
    "area, expected",
    [
        (COMB, _equal_area(COMB)),
        (SLANTED, _geodesic_area(SLANTED, step=1e-3)),
    ],
    ids=["10k-vertex-comb", "slanted-to-80N"],
)
def test_the_area_of_long_edges_on_a_coarse_grid(area, expected):
    # The area's work grows with the vertices, not the edges' length: the comb's
    # 10,003 vertices would be 5.5 million at one per 0.1°.
    assert _select([area], COARSE, COARSE_SHAPE)[3] == pytest.approx(expected, rel=1e-9)


def test_a_point_off_the_grid_is_dropped_beside_an_area_on_it():
    window, _, n_cells, _ = _select([Point(30.0, 30.0), box(0.2, 9.2, 0.8, 9.8)])

    assert _offsets(window) == (0, 0, 1, 1)
    assert n_cells == 1


def test_points_far_apart_read_every_cell_between_them():
    selection = resolve_spatial_window(
        [Point(0.5, 9.5), Point(9.5, 0.5)], GRID, "EPSG:4326", GRID_SHAPE
    )
    mask, n_cells, _ = calculate_spatial_coverage(selection, "EPSG:4326")

    assert selection.window_cells == 100
    assert n_cells == 2 and mask[0, 0] and mask[9, 9]


@pytest.mark.parametrize(
    "shapes, message",
    [
        ([box(30.0, 30.0, 31.0, 31.0)], "selected area"),
        ([box(10.0, 0.0, 11.0, 10.0)], "selected area"),  # touches the edge only
        ([box(10.0, -1.0, 11.0, 0.0)], "selected area"),  # touches a corner only
        ([Point(30.0, 30.0)], "selected point"),
        ([Point(10.0, 10.5)], "selected point"),
    ],
    ids=[
        "area-outside",
        "area-on-edge",
        "area-on-corner",
        "point-outside",
        "point-past-edge",
    ],
)
def test_an_area_with_nothing_on_the_grid_raises(shapes, message):
    with pytest.raises(SelectedAreaOutOfBoundsError, match=message):
        resolve_spatial_window(shapes, GRID, "EPSG:4326", GRID_SHAPE)


@pytest.mark.parametrize(
    "geometry",
    [
        {"type": "Point", "coordinates": [10.0, 5.5]},
        {
            "type": "Polygon",
            "coordinates": [[[8.0, 2.0], [12.0, 2.0], [12.0, 4.0], [8.0, 2.0]]],
        },
    ],
    ids=["point-on-edge", "polygon-across-edge"],
)
def test_a_shape_selects_the_same_bare_or_in_a_feature(geometry):
    model = SkopePointModel if geometry["type"] == "Point" else SkopePolygonModel
    bare = model(**geometry)
    wrapped = SkopeFeatureModel(type="Feature", geometry=geometry, properties={})

    window, mask, n_cells, area = _select(bare.shapes)
    wrapped_window, wrapped_mask, wrapped_cells, wrapped_area = _select(wrapped.shapes)

    assert _offsets(wrapped_window) == _offsets(window)
    assert (wrapped_mask == mask).all()
    assert (wrapped_cells, wrapped_area) == (n_cells, area)
    assert n_cells > 0


def test_chaco_mask_selects_part_interiors_and_excludes_holes(
    chaco_geometry, chaco_grid
):
    transform, grid_shape = chaco_grid
    (geometry,) = [shape(feature["geometry"]) for feature in chaco_geometry["features"]]
    window, mask, n_cells, _ = _select([geometry], transform, grid_shape)

    assert _offsets(window) == (4, 5, 239, 212)
    selected = np.zeros(grid_shape, dtype=bool)
    selected[window.toslices()] = mask
    rows, cols = np.indices(grid_shape)
    x = transform[2] + (cols + 0.5) * transform[0]
    y = transform[5] + (rows + 0.5) * transform[4]
    # Test the original geometry at cell centers independently of rasterization.
    np.testing.assert_array_equal(selected, contains_xy(geometry, x, y))
    assert not selected[44, 133]  # larger interior hole
    assert not selected[63, 120]  # gap between parts
    assert selected[214, 21] and selected[62, 238]  # separate parts
    assert n_cells == 3395
