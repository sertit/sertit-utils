# Copyright 2026, SERTIT-ICube - France, https://sertit.unistra.fr/
# This file is part of sertit-utils project
#     https://github.com/sertit/sertit-utils
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Geometry tools

You can use this only if you have installed sertit[full] or sertit[geo]
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from tqdm import tqdm

try:
    import geopandas as gpd
    import shapely
    from shapely import ops
    from shapely.errors import GeometryTypeError
    from shapely.geometry import Polygon, box
except ModuleNotFoundError as ex:  # pragma: no cover
    raise ModuleNotFoundError(
        "Please install 'geopandas' to use the 'vectors' package."
    ) from ex

from sertit import misc, utils, vectors
from sertit.logs import SU_NAME

if TYPE_CHECKING:
    from sertit.types import AnyPolygonType

LOGGER = logging.getLogger(SU_NAME)


def to_gdf(any_gpd_type: gpd.GeoDataFrame | gpd.GeoSeries) -> gpd.GeoDataFrame:
    """
    Converts a GeoPandas object to a :class:`geopandas:geopandas.GeoDataFrame`.

    This function accepts either a GeoDataFrame or :class:`geopandas:geopandas.GeoSeries` and ensures that the output is always a properly formatted GeoDataFrame.
    If the input is a GeoSeries, it is wrapped into a GeoDataFrame with the same geometry and coordinate reference system (CRS).

    Args:
        any_gpd_type (gpd.GeoDataFrame | gpd.GeoSeries): A GeoPandas object, either a GeoDataFrame or GeoSeries, to be converted into a GeoDataFrame.

    Returns:
        gpd.GeoDataFrame: A validated GeoDataFrame derived from the input GeoPandas object.

    Example:
        >>> from shapely import Polygon
        >>> geoseries = gpd.GeoSeries([Polygon([(0, 0), (0, 1), (1, 1)])], crs="EPSG:4326")
        >>> gdf = to_gdf(geoseries)
        >>> (len(gdf), gdf.crs.to_epsg())
        (1, 4326)
    """
    if isinstance(any_gpd_type, gpd.GeoSeries):
        any_gpd_type = gpd.GeoDataFrame(
            geometry=any_gpd_type.geometry, crs=any_gpd_type.crs
        )

    elif isinstance(any_gpd_type, gpd.GeoDataFrame):
        any_gpd_type = any_gpd_type

    return any_gpd_type


def ensure_gdf(function: Callable[..., Any]) -> Callable[..., Any]:
    """
    Ensure a :class:`geopandas:geopandas.GeoDataFrame` as input (converts the :class:`geopandas:geopandas.GeoSeries` into a GeoDataFrame and reads the paths)

    Args:
        function (Callable): Function to decorate

    Returns:
        Callable: decorated function

    Example:
        >>> from shapely import Polygon
        >>> @ensure_gdf
        ... def my_fct(gdf):
        ...     return len(gdf)
        >>> geoseries = gpd.GeoSeries([Polygon([(0, 0), (0, 1), (1, 1)])], crs="EPSG:4326")
        >>> my_fct(geoseries)  # The GeoSeries is converted to a GeoDataFrame
        1
    """

    @wraps(function)
    def wrapper(
        any_gpd_type: gpd.GeoDataFrame | gpd.GeoSeries, *args, **kwargs
    ) -> gpd.GeoDataFrame:
        """
        GeoPandas object wrapper
        Args:
            any_gpd_type (gpd.GeoDataFrame | gpd.GeoSeries): A GeoPandas object (or a path to a vector)
            *args: args
            **kwargs: kwargs

        Returns:
            Any: regular output
        """
        if any_gpd_type is None:
            raise ValueError("'any_gpd_type' shouldn't be None!")

        # Run fct
        out = function(
            to_gdf(any_gpd_type),
            *args,
            **kwargs,
        )

        return out

    return wrapper


def from_polygon_to_bounds(
    polygon: AnyPolygonType,
) -> tuple[float, float, float, float]:
    """
    Convert a :code:`shapely` polygon (or multipolygon) to its bounds,
    sorted as :code:`left, bottom, right, top`.

    Args:
        polygon (:any:`AnyPolygonType`): :class:`shapely:shapely.Polygon` to convert

    Returns:
        (float, float, float, float): left, bottom, right, top

    Example:
        >>> poly = Polygon(((0., 0.), (0., 1.), (1., 1.), (1., 0.), (0., 0.)))
        >>> from_polygon_to_bounds(poly)
        (0.0, 0.0, 1.0, 1.0)
    """
    left = polygon.bounds[0]  # xmin
    bottom = polygon.bounds[1]  # ymin
    right = polygon.bounds[2]  # xmax
    top = polygon.bounds[3]  # ymax

    assert left < right
    assert bottom < top

    return left, bottom, right, top


def from_bounds_to_polygon(
    left: float, bottom: float, right: float, top: float
) -> Polygon:
    """
    Convert the bounds to a :code:`shapely.polygon`.

    Args:
        left (float): Left coordinates
        bottom (float): Bottom coordinates
        right (float): Right coordinates
        top (float): Top coordinates

    Returns:
        :class:`shapely:shapely.Polygon`: Polygon corresponding to the bounds

    Example:
        >>> poly = from_bounds_to_polygon(0.0, 0.0, 1.0, 1.0)
        >>> poly.bounds
        (0.0, 0.0, 1.0, 1.0)
    """
    return box(min(left, right), min(top, bottom), max(left, right), max(top, bottom))


@ensure_gdf
def get_wider_exterior(vector: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Get the wider exterior of a :class:`shapely:shapely.MultiPolygon` as a :class:`shapely:shapely.Polygon`

    Args:
        vector (gpd.GeoDataFrame): Input vector

    Returns:
        :class:`geopandas:geopandas.GeoDataFrame`: The wider exterior

    Example:
        >>> from shapely import MultiPolygon
        >>> from shapely.geometry import box
        >>> footprint_raw = gpd.GeoDataFrame(
        ...     geometry=[MultiPolygon([box(0, 0, 1, 1), box(0, 0, 10, 10)])],
        ...     crs="EPSG:2154",
        ... )
        >>> wider = get_wider_exterior(footprint_raw)
        >>> (len(wider), float(wider.area.iloc[0]))
        (1, 100.0)
    """
    vector = vector.explode(index_parts=True)  # ty: ignore[invalid-assignment]

    # Get the footprint max (discard small holes stored in other polygons)
    wider = vector[vector.area == np.max(vector.area)]

    # Only select the exterior of this footprint(sometimes some holes persist)
    if not wider.empty:
        poly = Polygon(list(wider.exterior.iat[0].coords))
        wider = gpd.GeoDataFrame(geometry=[poly], crs=wider.crs)

        # Resets index as we only got one polygon left which should have index 0
        wider.reset_index(inplace=True)

    return wider


@ensure_gdf
def make_valid(gdf: gpd.GeoDataFrame, verbose=False) -> gpd.GeoDataFrame:
    """
    Repair geometries from a dataframe.

    Better to use :code:`gpd.make_valid` if you can.

    Args:
        gdf (gpd.GeoDataFrame): :class:`geopandas:geopandas.GeoDataFrame` to repair
        verbose (bool): Verbose invalid geometries

    Returns:
        gpd.GeoDataFrame: Repaired geometries

    Example:
        >>> from shapely import Polygon
        >>> bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1), (0, 0)])  # self-intersecting
        >>> raw = gpd.GeoDataFrame(geometry=[bowtie], crs="EPSG:4326")
        >>> bool(raw.is_valid[0])
        False
        >>> valid = make_valid(raw)
        >>> bool(valid.is_valid.all())
        True
    """
    try:
        gdf.geometry = gdf.geometry.make_valid()
    except AttributeError:  # pragma: no cover
        try:
            geos_logger = logging.getLogger("shapely.geos")
            previous_level = geos_logger.level
            if verbose:
                logging.debug(f"Invalid geometries:\n\t{gdf[~gdf.is_valid]}")
            else:
                geos_logger.setLevel(logging.CRITICAL)

            # Discard self-intersection and null geometries
            from shapely.validation import make_valid

            gdf.geometry = gdf.geometry.apply(make_valid)

            if not verbose:
                geos_logger.setLevel(previous_level)
        except ImportError:  # pragma: no cover
            import shapely

            LOGGER.warning(
                f"'make_valid' not available in 'shapely' (version {shapely.__version__} < 1.8). "
                f"The obtained vector may be broken !"
            )

    return gdf


@ensure_gdf
def simplify_footprint(
    footprint: gpd.GeoDataFrame, resolution: float, max_nof_vertices: int = 50
) -> gpd.GeoDataFrame:
    """
    Simplify footprint.

    Set a number of maximum vertices and this function will try to simplify the footprint to have less than this number of vertices.
    The tolerance will grow to try to respect this number of vertices.

    This function will loop over a number of pixels of tolerance [1, 2, 4, 8, 16, 32, 64, 128, 256]
    (tolerance of gpd.simplify == resolution * tol_pix)
    If in the end, the number of vertices is still too high, a warning will be emitted.

    Args:
        footprint (gpd.GeoDataFrame): Footprint to be simplified
        resolution (float): Corresponding resolution
        max_nof_vertices (int): Maximum number of vertices of the wanted footprint

    Returns:
        :class:`geopandas:geopandas.GeoDataFrame`: Simplified footprint

    Example:
        >>> import numpy as np
        >>> from shapely import Polygon
        >>> angles = np.linspace(0, 2 * np.pi, 200)
        >>> r = 1 + 0.1 * np.sin(10 * angles)
        >>> coords = list(zip(r * np.cos(angles), r * np.sin(angles)))
        >>> footprint_raw = gpd.GeoDataFrame(geometry=[Polygon(coords)], crs="EPSG:2154")
        >>> simplified = simplify_footprint(footprint_raw, 0.01)
        >>> len(simplified.geometry.iloc[0].exterior.coords) <= 50
        True
    """
    # Number of pixels of tolerance
    tolerance = [1, 2, 4, 8, 16, 32, 64, 128, 256]

    # Process only if given footprint is too complex (too many vertices)
    def simplify_geom(value):
        nof_vertices = len(value.exterior.coords)
        if nof_vertices > max_nof_vertices:
            for tol in tolerance:
                # Simplify footprint
                value = value.simplify(
                    tolerance=tol * resolution, preserve_topology=True
                )

                # Check if OK
                nof_vertices = len(value.exterior.coords)
                if nof_vertices <= max_nof_vertices:
                    break

        # WARNING if nof_vertices > max_nof_vertices
        nof_vertices = len(value.exterior.coords)
        if nof_vertices > max_nof_vertices:  # pragma: no cover
            LOGGER.warning(
                f"The number of vertices ({nof_vertices}) of your simplified footprint is higher than {max_nof_vertices}."
                f"However, it cannot be simplified further according to the given resolution ({resolution})."
            )

        return value

    footprint = footprint.explode(index_parts=True)  # ty: ignore[invalid-assignment]
    footprint.geometry = footprint.geometry.apply(simplify_geom)

    return footprint


@ensure_gdf
def fill_polygon_holes(
    gpd_results: gpd.GeoDataFrame, threshold: float | None = None
) -> gpd.GeoDataFrame:
    """
    Fill holes over a given threshold on the hole area (in meters) for all polygons of a :class:`geopandas:geopandas.GeoDataFrame`.
    If the threshold is set to None, every hole is filled.

    Args:
        gpd_results (gpd.GeoDataFrame): Geodataframe filled with drilled polygons
        threshold (float): Holes area threshold, in meters. If set to None, every hole is filled.

    Returns:
        gpd.GeoDataFrame: GeoDataFrame with filled holes

    Example:
        >>> from shapely import Polygon
        >>> hole_poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(3, 3), (7, 3), (7, 7), (3, 7)]])
        >>> holes = gpd.GeoDataFrame(geometry=[hole_poly], crs="EPSG:2154")
        >>> no_holes = fill_polygon_holes(holes)
        >>> len(no_holes.geometry.iloc[0].interiors)
        0
    """

    def _fill_polygon(polygon: Polygon, threshold: float | None = None):
        """
        Function used in apply in fill_polygon_holes
        """
        if threshold is not None:
            if threshold > 0 and len(polygon.interiors) > 0:
                new_interiors = list(polygon.interiors)
                for interior in polygon.interiors:
                    interior_poly = Polygon(np.array(interior.coords))
                    if interior_poly.area < threshold:
                        new_interiors.remove(interior)
                return Polygon(polygon.exterior, new_interiors)
            else:
                return polygon
        else:
            return Polygon(polygon.exterior)

    # Ensure the geometries are valid
    gpd_results = make_valid(gpd_results)

    # Check if vector is projected, if not convert it
    with vectors.utm_crs(gpd_results) as utm_results:
        # Explode the multipolygons
        utm_results = utm_results.explode(index_parts=False)

        # Keep only the exterior
        tqdm.pandas(desc="Processing objects")
        utm_results.geometry = utm_results.geometry.progress_apply(
            _fill_polygon, args=(threshold,)
        )

        # Dissolve and explode to remove polygons in polygons
        utm_results = utm_results.dissolve()
        gpd_results = utm_results.explode(index_parts=False)

    # Write back to file
    return gpd_results


@misc.strip_kwargs
def line_merge(lines: gpd.GeoDataFrame, **kwargs) -> gpd.GeoDataFrame:
    """
    :code:`shapely.line_merge` algorithm applied to a :class:`geopandas:geopandas.GeoDataFrame`.

    See the corresponding documentation for more insights about the details of this function.

    Args:
        lines (gpd.GeoDataFrame): :class:`shapely:shapely.MultiLineString` as a GeoDataFrame.
        **kwargs: Other :code:`shapely.line_merge` arguments
            Arguments the function doesn't accept are warned and dropped

    Returns:
        gpd.GeoDataFrame: GeoDataFrame composed of (Multi)LineStrings formed by combining the lines of the input GeoDataFrame

    Example:
        >>> from shapely import LineString
        >>> lines = gpd.GeoDataFrame(
        ...     geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 1), (2, 2)])],
        ...     crs="EPSG:4326",
        ... )
        >>> merged = line_merge(lines)
        >>> (len(merged), merged.geometry.iloc[0].geom_type)
        (1, 'LineString')
    """
    # Options shapely's ufunc doesn't accept are handled by 'strip_kwargs'
    merge_lines = shapely.line_merge(lines.dissolve().geometry.values, **kwargs)
    gdf = gpd.GeoDataFrame(geometry=merge_lines, crs=lines.crs)
    return gdf.explode(  # ty: ignore[invalid-explicit-return]
        ignore_index=True
    )


@ensure_gdf
def split(polygons: gpd.GeoDataFrame, splitter: gpd.GeoDataFrame):
    """
    Split polygons with polygons or lines.

    :code:`shapely.ops.split` algorithm applied to GeoDataFrames.

    Be careful: lines have to cut the whole polygon to work!
    Use :code:`geometry.line_merge` to merge your lines if needed.

    Args:
        polygons (gpd.GeoDataFrame): Polygons to split
        splitter (gpd.GeoDataFrame): Splitter to split the polygons

    Returns:
        :class:`geopandas:geopandas.GeoDataFrame`: Split GeoDataFrame

    Example:
        >>> from shapely import LineString
        >>> from shapely.geometry import box
        >>> poly = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:4326")
        >>> lines = gpd.GeoDataFrame(geometry=[LineString([(5, -1), (5, 11)])], crs="EPSG:4326")
        >>> split_poly = split(poly, splitter=lines)
        >>> len(split_poly)
        2
    """
    out = polygons.dropna(axis=1).geometry
    for _, split in splitter.iterrows():
        # Compute the boundary of the splitter polygon (to get a LineString)
        if split.geometry.area > 0:
            boundary = split.geometry.boundary
        else:
            boundary = split.geometry

        # Explode to prevent FeatureCollections
        try:
            # LineStrings
            out = (
                out.map(lambda geom: ops.split(geom, boundary).geoms).explode().dropna()  # noqa: B023
            )
        except GeometryTypeError:  # pragma: no cover
            # MultiLineStrings
            for line in boundary.geoms:
                out = (
                    out.map(lambda geom: ops.split(geom, line).geoms).explode().dropna()  # noqa: B023
                )

    return gpd.GeoDataFrame(geometry=out.explode(), crs=polygons.crs)


def intersects(
    input: gpd.GeoDataFrame,
    other: gpd.GeoDataFrame,
    buffer_on_input: float | None = None,
) -> gpd.GeoDataFrame:
    """
    Select the polygons of the input :class:`geopandas:geopandas.GeoDataFrame` that intersects the other one and return them.

    A buffer can be added on the input GeoDataFrame to be sure the intersection is ok.
    For example, when dealing with polygons and points on their borders, sometimes the points fall a tiny bit outside the polygon boundary and are not considered as intersecting.

    :code:`gpd.intersects` algorithm applied to whole GeoDataFrames.

    Args:
        input (gpd.GeoDataFrame): Input GeoDataFrame from which the polygons will be selected
        other (gpd.GeoDataFrame): Other GeoDataFrame that will intersect the first one
        buffer_on_input (float): Buffer size on the input GeoDataFrame

    Returns:
        gpd.GeoDataFrame: Polygons of the input that intersects the other GeoDataFrame

    Example:
        >>> from shapely.geometry import box
        >>> water = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:4326")
        >>> lakes = gpd.GeoDataFrame(
        ...     geometry=[box(5, 5, 15, 15), box(20, 20, 30, 30)],
        ...     crs="EPSG:4326",
        ... )
        >>> len(intersects(water, lakes))
        1
        >>> # A buffer can be used when the polygons almost touch each other (use it carefully!)
        >>> lake = gpd.GeoDataFrame(geometry=[box(10.01, 5, 15, 15)], crs="EPSG:4326")
        >>> len(intersects(water, lake))
        0
        >>> # Needs geoutils>=1.0 (for 'buffer_metric')
        >>> len(intersects(water, lake, buffer_on_input=0.1))  # doctest: +SKIP
        1
    """
    if buffer_on_input is not None:
        input_to_intersect = buffer(input, buffer_on_input)
    else:
        input_to_intersect = input

    return input[
        input_to_intersect.geometry.map(lambda x: x.intersects(other.geometry).any())
    ]


@misc.strip_kwargs
@ensure_gdf
def buffer(vector: gpd.GeoDataFrame, buffer_m: float, **kwargs) -> gpd.GeoDataFrame:
    """
    Add a buffer on a vector.

    :code:`gpd.buffer` algorithm returning a :class:`geopandas:geopandas.GeoDataFrame` instead of a :class:`geopandas:geopandas.GeoSeries`.

    Args:
        vector (gpd.GeoDataFrame): Input vector
        buffer_m (float): Buffer size in meters.
        **kwargs: Other arguments passed to :code:`geoutils.Vector.buffer_metric`
            Arguments the function doesn't accept are warned and dropped

    Returns:
        gpd.GeoDataFrame: Buffered vector

    Example:
        >>> from shapely import LineString
        >>> lines = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 0)])], crs="EPSG:2154")
        >>> float(lines.area[0])  # a line has no area
        0.0
        >>> # Needs geoutils>=1.0 (for 'buffer_metric')
        >>> buffer(lines, 10).area[0]  # doctest: +SKIP
        334.1592653589793
    """
    if kwargs:
        # TODO: https://github.com/GlacioHack/geoutils/issues/1027
        vector_bfd = vector.copy()
        vector_bfd.geometry = vector_bfd.buffer(buffer_m, **kwargs)
        return vector_bfd
    else:
        return vector.vct.buffer_metric(buffer_size=buffer_m, **kwargs)


@misc.strip_kwargs
def nearest_neighbors(
    src_gdf: gpd.GeoDataFrame,
    candidates_gdf: gpd.GeoDataFrame,
    method: Literal["k_neighbors", "radius"],
    k_neighbors: int | None = None,
    radius: float | None = None,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each point in src_gdf, find the closest point in candidates_gdf and return them
    with their distances (in the CRS coordinates).

    Closest points are:

    - if method == :code:`k_neighbors`: the k closest neighbors
    - if method == :code:`radius`: the neighbors inside this radius (in the crs coordinates, better done with projected geometries)

    Args:
        src_gdf (gpd.GeoDataFrame): Source geodataframe
        candidates_gdf (gpd.GeoDataFrame): Candidates geodataframe
        method (str): 'k_neighbors' or 'radius'
        k_neighbors (int): Number of neighbors to be looked for
        radius (float): Radius in which to find the neighbors
        **kwargs: Other arguments passed to :code:`sklearn.BallTree.query`
            (if :code:`method='k_neighbors'`) or :code:`sklearn.BallTree.query_radius` (if :code:`method='radius'`).
            Arguments the query doesn't accept are warned and dropped

    Returns:
        (np.ndarray, np.ndarray): closest samples, distances

    Example:
        >>> from shapely import Point
        >>> src = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(10, 0)], crs="EPSG:4326")
        >>> candidates = gpd.GeoDataFrame(
        ...     geometry=[Point(1, 0), Point(5, 0), Point(50, 0)],
        ...     crs="EPSG:4326",
        ... )
        >>> indices, _ = nearest_neighbors(src, candidates, method="radius", radius=10)
        >>> [len(i) for i in indices]
        [2, 2]
        >>> indices, _ = nearest_neighbors(src, candidates, method="k_neighbors", k_neighbors=1)
        >>> [len(i) for i in indices]
        [1, 1]
    """
    # Parse coordinates from points and insert them into a numpy array as RADIANS
    src = [(val.xy[0][0], val.xy[1][0]) for val in src_gdf.geometry.values]
    candidates = [
        (val.xy[0][0], val.xy[1][0]) for val in candidates_gdf.geometry.values
    ]

    # Find the nearest points
    # -----------------------
    # closest ==> index in right_gdf that corresponds to the closest point
    # dist ==> distance between the nearest neighbors (in the crs coordinates)
    if method == "k_neighbors":
        assert k_neighbors is not None, (
            "You need to specify a 'k_neighbors' value if the chosen method is 'k_neighbors'."
        )
        closest_samples, distances = _get_k_nearest(
            src_points=src, candidates=candidates, k_neighbors=k_neighbors, **kwargs
        )
    else:
        assert radius is not None, (
            "You need to specify a 'radius' value if the chosen method is 'radius'."
        )
        closest_samples, distances = _get_radius_nearest(
            src_points=src, candidates=candidates, radius=radius, **kwargs
        )

    return closest_samples, distances


@utils.requires(("sklearn", "nearest_neighbors"))
def _get_k_nearest(
    src_points: list[tuple[float, float]],
    candidates: list[tuple[float, float]],
    k_neighbors: int,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each point in src_gdf, find the nearest k points in candidates_gdf and return them with their distance.

    Args:
        src_points (list[tuple[float, float]]): Source points
        candidates (list[tuple[float, float]]): Candidate points
        k_neighbors (int): Number of neighbors to be looked for
        **kwargs: Other arguments passed to :code:`sklearn.BallTree.query`
            Arguments it doesn't accept are warned and dropped

    Returns:
        (np.ndarray, np.ndarray): closest samples, distances
    """
    from sklearn.neighbors import BallTree

    # Create tree from the candidate points
    tree = BallTree(candidates, leaf_size=15)

    # Find the closest points and distances
    # (options the query doesn't accept are handled by 'strip_kwargs')
    closest_dist, closest = tree.query(
        src_points, k=min(k_neighbors, len(candidates)), **kwargs
    )

    # Return indices and distances
    return closest, closest_dist


@utils.requires(("sklearn", "nearest_neighbors"))
def _get_radius_nearest(
    src_points: list[tuple[float, float]],
    candidates: list[tuple[float, float]],
    radius: float,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each point in src_gdf, find the points in candidates_gdf inside the given radius and return them with their distance.

    Args:
        src_points (list[tuple[float, float]]): Source points
        candidates (list[tuple[float, float]]): Candidate points
        radius (float): Radius for the search
        **kwargs: Other arguments passed to :code:`sklearn.BallTree.query_radius`
            Arguments it doesn't accept are warned and dropped

    Returns:
        (np.ndarray, np.ndarray): closest samples, distances
    """
    from sklearn.neighbors import BallTree

    # Create tree from the candidate points
    tree = BallTree(candidates, leaf_size=15)

    # Find the closest points and distances
    closest, closest_dist = tree.query_radius(
        src_points,
        r=radius,
        return_distance=True,
        **kwargs,
    )

    # Return indices and distances
    return closest, closest_dist


@ensure_gdf
def force_2d(vect: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Have the :code:`force_2d` function even with :code:`geopandas < 1.0.0`

    Args:
        vect (gpd.GeoDataFrame): :class:`geopandas:geopandas.GeoDataFrame` to convert to 2D

    Returns:
        gpd.GeoDataFrame: GeoDataFrame with 2D geometries

    Example:
        >>> from shapely import Point
        >>> vect = gpd.GeoDataFrame(geometry=[Point(0, 0, 0)], crs="EPSG:4326")
        >>> force_2d(vect).geometry[0].has_z
        False
    """
    try:
        vect.geometry = vect.geometry.force_2d()
    except AttributeError:  # pragma: no cover
        vect.geometry = vect.geometry.apply(shapely.force_2d)

    return vect


@ensure_gdf
def force_3d(vect: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Have the :code:`force_3d` function even with :code:`geopandas < 1.0.0`

    Args:
        vect (gpd.GeoDataFrame): :class:`geopandas:geopandas.GeoDataFrame` to convert to 3D

    Returns:
        gpd.GeoDataFrame: GeoDataFrame with 3D geometries

    Example:
        >>> from shapely import Point
        >>> vect = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:4326")
        >>> force_3d(vect).geometry[0].has_z
        True
    """
    try:
        vect.geometry = vect.geometry.force_3d()
    except AttributeError:  # pragma: no cover
        vect.geometry = vect.geometry.apply(shapely.force_3d)
    return vect
