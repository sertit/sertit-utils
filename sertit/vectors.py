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
Vectors tools

You can use this only if you have installed sertit[full] or sertit[geo]
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import tarfile
import tempfile
import zipfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

try:
    import geopandas as gpd
    from shapely import Polygon, wkt
    from shapely.geometry.base import BaseGeometry
except ModuleNotFoundError as ex:  # pragma: no cover
    raise ModuleNotFoundError(
        "Please install 'geopandas' to use the 'vectors' package."
    ) from ex

from sertit import AnyPath, archives, files, geometry, logs, misc, path, s3, strings
from sertit.logs import SU_NAME

if TYPE_CHECKING:
    from pyproj import CRS

    from sertit.types import AnyPathStrType, AnyPathType, AnyVectorType

try:
    import geoutils as gu
except ModuleNotFoundError as ex:  # pragma: no cover
    raise ModuleNotFoundError(
        "Please install 'geoutils' to use the 'vectors' package."
    ) from ex

LOGGER = logging.getLogger(SU_NAME)

EPSG_4326 = "EPSG:4326"
RGF_93 = "EPSG:2154"
WGS84 = EPSG_4326

EXT_TO_DRIVER = {
    ".shp": "ESRI Shapefile",
    ".kml": "KML",
    ".kmz": "KMZ",
    ".json": "GeoJSON",
    ".geojson": "GeoJSON",
    ".gml": "GML",
}

SHP_CO_FILES = [".dbf", ".prj", ".sbn", ".sbx", ".shx", ".sld"]


def is_geopandas_1_0() -> bool:
    """
    Is geopandas at least 1.0.0. The default engine changes from fiona to pyogrio.

    Returns:
        bool: True if geopandas >= 1.0.0

    Example:
        >>> isinstance(is_geopandas_1_0(), bool)
        True
    """
    return misc.compare_version("geopandas", "1.0.0", ">=")


def use_pyogrio() -> bool:
    """
    Is the geopandas engine set to pyogrio (i.e. geopandas >= 1.0.0 and pyogrio installed).

    Returns:
        bool: True if the geopandas engine is pyogrio

    Example:
        >>> isinstance(use_pyogrio(), bool)
        True
    """
    has_pyogrio = False
    with contextlib.suppress(Exception):
        import pyogrio  # noqa

        has_pyogrio = True

    return is_geopandas_1_0() and has_pyogrio


if use_pyogrio():
    gpd.options.io_engine = "pyogrio"
    from pyogrio.errors import DataSourceError
    from shapely.errors import GEOSException

    CPLE_AppDefinedError = Exception
else:  # pragma: no cover
    gpd.options.io_engine = "fiona"
    try:
        from fiona._err import CPLE_AppDefinedError  # type: ignore[no-redef]
        from fiona.errors import DriverError as DataSourceError
        from fiona.errors import UnsupportedGeometryTypeError as GEOSException
    except ModuleNotFoundError as ex:
        raise ModuleNotFoundError(
            "Please install 'pyogrio' or 'fiona' to use the 'vectors' package."
        ) from ex

# Handle errors changing from fiona to pyogrio
DataSourceError = DataSourceError
GEOSException = GEOSException
CPLE_AppDefinedError = CPLE_AppDefinedError


def to_utm_crs(lon: float, lat: float) -> CRS:  # noqa: F821
    """
    Find the EPSG code of the UTM CRS from a lon/lat in WGS84.

    Args:
        lon (float): Longitude (WGS84, epsg:4326)
        lat (float): Latitude (WGS84, epsg:4326)

    Returns:
        pyproj.CRS: UTM CRS

    Example:
        >>> crs = to_utm_crs(lon=7.8, lat=48.6)  # Strasbourg
        >>> crs.to_epsg()
        32632
    """
    # Manage the case with centroids etc. that are already written as arrays
    try:
        point = gpd.points_from_xy([lon], [lat])
    except ValueError:
        point = gpd.points_from_xy(lon, lat)

    return gpd.GeoDataFrame(geometry=point, crs=EPSG_4326).estimate_utm_crs()


def get_geodf(
    geom: BaseGeometry | list[BaseGeometry] | list[float] | gpd.GeoSeries,
    crs: CRS | str | int,
) -> gpd.GeoDataFrame:
    """
    Get a :class:`geopandas:geopandas.GeoDataFrame` from a geometry and a crs

    Args:
        geom (BaseGeometry | list | gpd.GeoSeries): List of Polygons, or :class:`shapely:shapely.Polygon` or bounds
        crs (str): CRS of the polygon

    Returns:
        gpd.GeoDataFrame: Geometry as a geodataframe

    Example:
        >>> poly = Polygon(((0., 0.), (0., 1.), (1., 1.), (1., 0.), (0., 0.)))
        >>> geodf = get_geodf(poly, crs=WGS84)
        >>> (len(geodf), geodf.crs.to_epsg())
        (1, 4326)
    """
    if isinstance(geom, list):
        if isinstance(geom[0], BaseGeometry):
            pass
        else:
            try:
                geom = [geometry.from_bounds_to_polygon(*geom)]
            except TypeError as ex:
                raise TypeError(
                    "Give the extent as 'left', 'bottom', 'right', and 'top'"
                ) from ex
    elif isinstance(geom, BaseGeometry):
        geom = [geom]
    elif isinstance(geom, gpd.GeoSeries):
        geom = geom.geometry
    else:
        raise TypeError("geometry should be a list or a Geometry.")

    return gpd.GeoDataFrame(geometry=geom, crs=crs)


def set_kml_driver() -> None:
    """
    Set the KML driver for Fiona data (use at your own risk!)

    Only useful with :code:`geopandas <1.0.0` or with the :code:`fiona` engine

    Example:
        >>> set_kml_driver()

    """
    try:  # pragma: no cover
        import fiona

        drivers = fiona.drvsupport.supported_drivers

        if "LIBKML" not in drivers:
            drivers["LIBKML"] = "rw"
        if "KML" not in drivers:  # Just in case
            drivers["KML"] = "rw"
    except ImportError:
        pass


def get_aoi_wkt(aoi_path: AnyPathStrType, as_str: bool = True) -> tuple[str | Polygon]:
    """
    Get AOI formatted as a WKT from files that can be read by Fiona (like shapefiles, ...)
    or directly from a WKT file. KML is forced (use at your own risk!).

    See: https://fiona.readthedocs.io/en/latest/fiona.html#fiona.open

    It is assumed that:

    - only **one** polygon composes the AOI (as only the first one is read)
    - it should be specified in lat/lon (WGS84) if a WKT file is provided

    Args:
        aoi_path (:any:`AnyPathStrType`): Absolute or relative path to an AOI.
            Its format should be WKT or any format read by Fiona, like shapefiles.
        as_str (bool): If True, return WKT as a str, otherwise as a shapely geometry

    Returns:
        str | :class:`shapely:shapely.Polygon`: AOI formatted as a WKT stored in lat/lon

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     aoi_path = AnyPath(tmp) / "aoi.wkt"  # OK with ESRI Shapefile, geojson, WKT, KML...
        ...     _ = aoi_path.write_text("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))")
        ...     print(get_aoi_wkt(aoi_path).startswith("POLYGON (("))
        ...     print(isinstance(get_aoi_wkt(aoi_path, as_str=False), Polygon))
        ...
        True
        True
    """
    aoi_path = AnyPath(aoi_path)
    if not aoi_path.is_file():
        raise FileNotFoundError(f"AOI file {aoi_path} does not exist.")

    if aoi_path.suffix == ".wkt":
        try:
            with aoi_path.open() as aoi_f:
                aoi = wkt.load(aoi_f)
        except Exception as ex:  # pragma: no cover
            raise ValueError("AOI WKT cannot be read") from ex
    else:
        try:
            # Open file
            aoi_file = read(aoi_path, crs=EPSG_4326)

            # Get envelope polygon
            geom = aoi_file["geometry"]
            if len(geom) > 1:  # pragma: no cover
                LOGGER.warning(
                    "Your AOI contains several polygons. Only the first will be treated !"
                )
            polygon = geom[0].convex_hull

            # Convert to WKT
            aoi = wkt.loads(str(polygon))

        except Exception as ex:  # pragma: no cover
            raise ValueError("AOI cannot be read by Fiona") from ex

    # Convert to string if needed
    if as_str:
        aoi = wkt.dumps(aoi)

    LOGGER.debug(f"Specified AOI in WKT: {aoi}")
    return aoi


def shapes_to_gdf(
    shapes: Generator[tuple[dict[str, Any], Any], None, None], crs: CRS | str | int
) -> gpd.GeoDataFrame:
    """
    Convert rasterio shapes to geodataframe

    Args:
        shapes (Generator): Shapes from rasterio
        crs (str): Wanted CRS of the vector. If None, use the source CRS.

    Returns:
        :class:`geopandas:geopandas.GeoDataFrame`: Shapes as a GeoDataFrame

    Example:
        >>> shapes = [
        ...     ({"type": "Polygon",
        ...       "coordinates": [[[0, 0], [0, 1], [1, 1], [1, 0], [0, 0]]]}, 1),
        ...     ({"type": "Polygon",
        ...       "coordinates": [[[2, 2], [2, 3], [3, 3], [3, 2], [2, 2]]]}, 2),
        ... ]
        >>> gdf = shapes_to_gdf(iter(shapes), crs=WGS84)
        >>> (len(gdf), gdf.crs.to_epsg())
        (2, 4326)
    """

    def _to_polygons(val: Any) -> Polygon:
        """
        Convert to polygon (to be used in pandas) -> convert the geometry column

        Args:
            val (Any): Pandas value that has a "coordinates" field

        Returns:
            :class:`shapely:shapely.Polygon`: Pandas value as a Polygon
        """
        # Donut cases
        if len(val["coordinates"]) > 1:
            poly = Polygon(val["coordinates"][0], val["coordinates"][1:])
        else:
            poly = Polygon(val["coordinates"][0])
            pass

        return poly

    # Convert results to pandas (because of invalid geometries) and save it
    pd_results = pd.DataFrame(
        shapes,
        columns=["geometry", "raster_val"],  # ty: ignore[invalid-argument-type]
    )

    if not pd_results.empty:
        # Convert to proper polygons(correct geometries)
        pd_results.geometry = pd_results.geometry.apply(_to_polygons)

    # Convert to geodataframe with correct geometry
    gdf = gpd.GeoDataFrame(pd_results, geometry=pd_results.geometry, crs=crs)

    # Return valid geometries
    gdf = geometry.make_valid(gdf)

    return gdf


@misc.strip_kwargs
def write(gdf: gpd.GeoDataFrame, path: AnyPathStrType, **kwargs) -> None:
    """
    Write vector to disk, managing the common drivers automatically.

    Args:
        gdf (gpd.GeoDataFrame): :class:`geopandas:geopandas.GeoDataFrame` to write on disk
        path (:any:`AnyPathStrType`): Where to write on disk
        **kwargs: Other arguments passed to :code:`geopandas.GeoDataFrame.to_file`
            (i.e. :code:`encoding`).
            Options the driver doesn't support are warned and dropped.

    Example:
        >>> import tempfile
        >>> from shapely import Polygon
        >>> from sertit import AnyPath
        >>> from sertit.vectors import WGS84, get_geodf, write
        >>> geodf = get_geodf(Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]), crs=WGS84)
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = AnyPath(tmp) / "my_vector.geojson"
        ...     write(geodf, out)
        ...     out.exists()
        True
    """
    path = AnyPath(path)

    driver = kwargs.pop("driver", None)
    if not driver:
        driver = EXT_TO_DRIVER.get(path.suffix)
        if driver == "KML":
            set_kml_driver()
        elif driver == "KMZ":
            raise NotImplementedError("Impossible to write a KMZ for now.")

    # Driver options it doesn't support are warned and dropped (by 'strip_kwargs')
    gdf.to_file(
        str(path),  # ty: ignore[invalid-argument-type]
        driver=driver,
        **misc.prune_dict(kwargs, ["window"]),
    )


def copy(src_path: AnyPathStrType, dst_path: AnyPathStrType) -> AnyPathType:
    """
    Copy a vector (handles the additional files that come with shapefiles)

    Args:
        src_path (:any:`AnyPathStrType`): Source Path
        dst_path (:any:`AnyPathStrType`): Destination Path (file or folder)

    Returns:
        AnyPathType: Path to copied vector

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     src = base / "aoi.shp"
        ...     _ = src.write_text("x")
        ...     _ = (base / "aoi.dbf").write_text("y")  # shapefile companion file
        ...     out_dir = base / "out"
        ...     out_dir.mkdir()
        ...     res = copy(src, out_dir / "aoi.shp")
        ...     (res.name, (out_dir / "aoi.dbf").exists())
        ('aoi.shp', True)
    """
    src_path = AnyPath(src_path)
    dst_path = AnyPath(dst_path)

    if not dst_path.is_file():
        dst_path = files.copy(src_path, dst_path)

        # Add files that come with shape
        shp_co_files = [
            file
            for file in src_path.parent.glob(f"{path.get_filename(src_path)}.*")
            if file.suffix in SHP_CO_FILES
        ]
        for co_file in shp_co_files:
            files.copy(co_file, dst_path.with_suffix(co_file.suffix))

    return dst_path


def read(
    vector: AnyVectorType | gpd.GeoSeries | None = None,
    crs: CRS | str | int | None = None,
    archive_regex: str | None = None,
    window: Any | None = None,
    **kwargs,
) -> gpd.GeoDataFrame:
    """
    Read any vector:

    - if KML/KMZ: sets correctly the drivers and open layered KML (you may need :code:`ogr2ogr` to make it work !)
    - if archive (only zip or tar), use a regex to look for the vector inside the archive. You can use this `site <https://regexr.com/>`_ to build your regex.
    - if GML: manages the empty errors

    Handles a lot of exceptions and has fallback mechanisms with :code:`ogr2ogr` (if in :code:`PATH`)

    Handles both on disk and cloud-stored vectors.

    Adds two attributes to your vector:

    - :code:`path`: File path
    - :code:`name`: File name

    If vector object is passed:

    - in case of :code:`geopandas.GeoSeries`: A :code:`geopandas.GeoDataFrame` is created from it
    - in case of :code:`geopandas.GeoDataFrame`: returned as is

    Args:
        vector (AnyVectorType | gpd.GeoSeries): Path to vector to read or vector itself. In case of archive, path to the archive.
        crs: Wanted CRS of the vector. If None, use the source CRS.
        archive_regex (str): [Archive only] Regex for the wanted vector inside the archive
        window (Any): Anything that can be returned as a bbox (i.e. path, :class:`geopandas:geopandas.GeoDataFrame`, Iterable, ...).
            In case of an iterable, assumption is made it corresponds to geographic bounds.
            Mimics the :code:`window` argument of :py:func:`sertit.rasters.read`. If given, :code:`bbox` is ignored.
        **kwargs: Additional arguments passed to :code:`geoutils.open_vector`.
            Open options the driver doesn't support are warned by pyogrio.
            You can also give :code:`file_list`, the list of files of the archive to get the vector from, as this operation is expensive when done with large archives stored on the cloud.
            You can also set :code:`compute_sindex=False` to avoid computing the spatial index of the vector.

    Returns:
        gpd.GeoDataFrame: Read vector as a GeoDataFrame

    Examples:
        >>> import tempfile
        >>> import zipfile
        >>> from shapely import Polygon
        >>> from sertit import AnyPath
        >>> from sertit.vectors import WGS84, get_geodf, read
        >>>
        >>> # Usual: pass a GeoDataFrame directly
        >>> geodf = get_geodf(Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]), crs=WGS84)
        >>> vec = read(geodf, crs=WGS84)
        >>> (len(vec), vec.crs.to_epsg())
        (1, 4326)
        >>>
        >>> # From a file
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     vec_path = AnyPath(tmp) / "vector.geojson"
        ...     geodf.to_file(vec_path, driver="GeoJSON")
        ...     vec = read(vec_path, crs=WGS84)
        ...     vec.attrs["name"]
        'vector'
        >>>
        >>> # From an archive (the name is the archive stem)
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     arch_path = AnyPath(tmp) / "zip.zip"
        ...     with zipfile.ZipFile(str(arch_path), "w") as z:
        ...         _ = z.writestr("vec/vector.geojson", geodf.to_json())
        ...     vec = read(arch_path, archive_regex=r".*vector.geojson")
        ...     vec.attrs["name"]
        'zip'
    """
    if vector is None:
        if "vector_path" in kwargs:
            logs.deprecation_warning(
                "'vector_path' is deprecated in 'vectors.read'. Please give 'vector' instead."
            )
            vector = kwargs.pop("vector_path")
        else:
            raise ValueError("No vector is given.")

    # Internal kwargs (not engine open options)
    compute_sindex = kwargs.pop("compute_sindex", True)
    file_list = kwargs.pop("file_list", None)

    # Take care of vector objects
    if isinstance(vector, (gpd.GeoDataFrame, gpd.GeoSeries)):
        vect = geometry.to_gdf(vector)
        if crs is not None:
            vect = vect.to_crs(crs)
        return vect

    # Default values
    gpd_vect_path = str(vector)
    arch_path: str | None = None

    # -- Manage window and convert it to a bbox
    if window is not None:
        try:
            bbox = read(window)
        except (FileNotFoundError, TypeError):
            # Convert ndarray to tuple
            bbox = tuple(window) if isinstance(window, np.ndarray) else window

        kwargs["bbox"] = bbox

    # -- Manage the path formatting (create the path to be read by GeoPandas, the archive path if needed, ...)
    vector = AnyPath(vector)

    # Manage formatted archive file (fsspec style for example)
    if "!" in str(vector):
        split_vect = str(vector).split("!")
        archive_regex = ".*{}".format(split_vect[1].replace(".", r"\."))
        # Keep the per-path storage options for the cloud read configuration
        vector = AnyPath(split_vect[0], **vector.storage_options)

    # Manage archive case
    if vector.suffix in [".tar", ".zip"]:
        prefix = vector.suffix[-3:]
        if file_list is None:
            file_list = archives.get_archived_file_list(vector)

        try:
            regex = re.compile(archive_regex)  # type: ignore[type-var,assignment] # ty: ignore[no-matching-overload]
            arch_path = list(filter(regex.match, file_list))[0]

            # Different template if on cloud or not... (only tested with S3)
            if path.is_cloud_path(vector):
                gpd_vect_path = f"{prefix}+{vector}!{arch_path}"
            else:
                gpd_vect_path = f"{prefix}://{vector}!{arch_path}"
        except IndexError as exc:
            raise FileNotFoundError(
                f"Impossible to find vector {archive_regex} in {path.get_filename(vector)}"
            ) from exc
    # Don't read tar.gz archives (way too slow)
    elif vector.suffixes == [".tar", ".gz"]:
        raise TypeError(
            ".tar.gz files are too slow to be read from inside the archive. Please extract them instead."
        )

    # Check existence of the file (here and not before to handle fsspec cases with '!')
    vector = AnyPath(vector)

    # GDAL-based readers use process-global config options: for cloud vectors, apply
    # sertit's S3 settings overridden by the per-path storage options carried by the
    # UPath object, in a temporary environment (multi-endpoint and multi-credential)
    with (
        s3.temp_gdal_config(vector.storage_options)
        if path.is_cloud_path(vector)
        else contextlib.nullcontext()
    ):
        if not vector.exists():
            # Handle vectors as a GDB layer
            if ".gdb" in str(vector.parent):
                try:
                    vect = _read_vector_core(
                        str(vector.parent),
                        vector.parent,
                        arch_path,
                        crs,
                        layer=vector.name,
                    )
                except Exception as ex:
                    raise FileNotFoundError(
                        f"Impossible to retrieve AOI ({vector.name}) saved into the gdb: {str(vector.parent)}. Please save it on disk first."
                    ) from ex
            else:
                raise FileNotFoundError(f"Non-existing vector: {vector}")
        else:
            # Read vector
            vect = _read_vector_core(gpd_vect_path, vector, arch_path, crs, **kwargs)

    # Add some attributes
    vect.attrs["path"] = str(vector)
    vect.attrs["name"] = path.get_filename(vector)

    # Generate spatial index for optimization
    with contextlib.suppress(AttributeError):
        if compute_sindex and not vect.has_sindex:
            vect.sindex  # noqa

    return vect


def _open_vector(gpd_vect_path: str, **kwargs) -> gpd.GeoDataFrame:
    """
    Open a vector with geoutils, changing the default behaviour of
    :code:`geoutils.open_vector` from :code:`load=False` to :code:`load=True`
    (i.e. returning the data as a :code:`GeoDataFrame` instead of an open vector resource).

    Args:
        gpd_vect_path (str): Resolved vector path (readable by geopandas)
        **kwargs: Other arguments passed to :code:`geoutils.open_vector`

    Returns:
        :class:`geopandas:geopandas.GeoDataFrame`: The opened vector
    """
    return gu.open_vector(gpd_vect_path, load=True, **kwargs)


def _read_vector_core(
    gpd_vect_path: str, raw_path: AnyPathStrType, arch_path: str | None, crs, **kwargs
):
    """
    Read vector (core function) with correctly formatted paths.

    Handles a lot of exceptions, reads KML, and has fallback mechanisms with ogr2ogr (if in PATH)

    Args:
        gpd_vect_path (str): Resolved vector path (readable by geopandas)
        raw_path (:any:`AnyPathStrType`): Path to vector to read. In case of archive, path to the archive.
        arch_path (str): If archived vector, path to the vector file inside the archive (from the root of the archive)
        crs: Wanted CRS of the vector. If None, use the source CRS.
        **kwargs: Other arguments passed to :code:`gu.open_vector`

    Returns:
        :class:`geopandas:geopandas.GeoDataFrame`: Read vector as a GeoDataFrame
    """
    tmp_dir = None

    # -- Open vector
    try:
        # Discard some weird error concerning a NULL pointer that outputs a ValueError (as we already except it)
        fiona_logger = logging.getLogger("fiona")
        fiona_logger.setLevel(logging.CRITICAL)

        # Manage KML driver
        if gpd_vect_path.endswith(".kml") or gpd_vect_path.endswith(".kmz"):
            vect = _read_kml(gpd_vect_path, raw_path, arch_path, tmp_dir, **kwargs)
        else:
            vect = _open_vector(gpd_vect_path, **kwargs)

        # Manage naive geometries
        try:
            if vect.crs and crs:
                vect = vect.to_crs(crs)
        except AttributeError:
            # Pyogrio don't create crs columns for dbf files for example
            pass

        # Set fiona logger back to what it was
        fiona_logger.setLevel(logging.INFO)
    except DataSourceError:  # pragma: no cover
        raise
    except (ValueError, GEOSException, IndexError) as ex:
        if "Use a.any() or a.all()" in str(ex):
            raise
        # Do not print warning for null layer
        elif "Null layer" not in str(ex):
            LOGGER.warning(ex)
        vect = gpd.GeoDataFrame(geometry=[], crs=crs)
    except CPLE_AppDefinedError as ex:
        # CPLE_AppDefinedError is not a pyogrio exception and this is therefore too broad
        if use_pyogrio() and kwargs.get("engine") != "fiona":
            raise ex

        # Last try to read this vector
        # Needs ogr2ogr here
        if shutil.which("ogr2ogr"):  # pragma: no cover
            # Open as geojson
            tmp_dir = tempfile.TemporaryDirectory()
            vect_path_gj = ogr2gpkg(raw_path, tmp_dir.name, arch_path)
            vect = _open_vector(vect_path_gj, **kwargs)
            vect.crs = None
        else:  # pragma: no cover
            # Do not print warning for null layer
            if "Null layer" not in str(ex):
                LOGGER.warning(ex)
            vect = gpd.GeoDataFrame(geometry=[], crs=crs)

    # Clean if needed
    if tmp_dir:  # pragma: no cover
        tmp_dir.cleanup()

    return vect


def _read_kml(
    gpd_vect_path: str,
    raw_path: AnyPathStrType,
    arch_path: str | None = None,
    tmp_dir=None,
    **kwargs,
) -> gpd.GeoDataFrame:
    """
    Reader of KML data

    Args:
        gpd_vect_path (str): Resolved vector path (readable by geopandas)
        raw_path (:any:`AnyPathStrType`): Path to vector to read. In case of archive, path to the archive.
        arch_path: If archived vector, path to the vector file inside the archive (from the root of the archive)
        tmp_dir: Temporary directory
        **kwargs: Additional arguments used in gu.open_vector

    Returns:
        :class:`geopandas:geopandas.GeoDataFrame`: KML as a geopandas GeoDataFrame

    """
    vect = gpd.GeoDataFrame()
    driver = "KML" if gpd_vect_path.endswith(".kml") else "KMZ"
    engine = kwargs.pop("engine", None)

    # Errors reading KML and KMZ with pyogrio until v0.12.0
    # https://github.com/geopandas/pyogrio/issues/543
    # https://github.com/geopandas/pyogrio/issues/444
    from importlib.metadata import version

    use_pyogrio_here = use_pyogrio()
    if misc.compare_version("pyogrio", "0.12.0", "<"):
        engine = "fiona"
        use_pyogrio_here = False

    if use_pyogrio_here and engine != "fiona":
        try:
            import pyogrio

            for layer in pyogrio.list_layers(gpd_vect_path):
                try:
                    vect_layer = _open_vector(
                        gpd_vect_path,
                        driver=driver,
                        layer=layer[0],
                        engine=engine,
                        **kwargs,
                    )
                    if not vect_layer.empty:
                        vect = pd.concat([vect, vect_layer])
                except ValueError:
                    pass  # Except Null Layer

            # Reset index
            vect.reset_index(inplace=True, drop=True)
        except DataSourceError:  # pragma: no cover
            LOGGER.error(
                f"Error in reading {path.get_filename(gpd_vect_path)}. geopandas: {version('geopandas')},  pyogrio: {version('pyogrio')}, engine: {engine}"
            )
    else:
        import fiona

        set_kml_driver()

        # Document tags in KML file are separate layers for GeoPandas.
        # When you try to get the KML content, you actually get the first layer.
        # So you need for loop for iterating over layers.
        # https://gis.stackexchange.com/questions/328525/geopandas-read-file-only-reading-first-part-of-kml/328554
        for layer in fiona.listlayers(gpd_vect_path):
            try:
                vect_layer = _open_vector(
                    gpd_vect_path, driver=driver, layer=layer, engine=engine, **kwargs
                )
                if not vect_layer.empty:  # pragma: no cover
                    # KML files are always in WGS84 (and does not contain this information)
                    # vect_layer.set_crs(EPSG_4326, inplace=True, allow_override=True)
                    vect = pd.concat([vect, vect_layer])
                    vect.set_crs(EPSG_4326, inplace=True, allow_override=True)
            except ValueError:
                pass  # Except Null Layer

    # Workaround for archived KML -> they may be empty
    # Convert KML to GeoJSON
    # Needs ogr2ogr here
    if vect.empty:
        if shutil.which("ogr2ogr"):
            LOGGER.debug(
                "Impossible to open your KML file with Python. Using 'ogr2ogr' to convert it into a more readable format."
            )
            # Open the geojson
            if not tmp_dir:
                tmp_dir = tempfile.TemporaryDirectory()

            vect_path_gj = ogr2gpkg(raw_path, tmp_dir.name, arch_path)
            vect = _open_vector(vect_path_gj, **kwargs)
        else:  # pragma: no cover
            # Try reading it in a basic manner
            LOGGER.warning(
                "Missing `ogr2ogr` in your PATH, your KML may be incomplete. "
                "(KML files can contain unsupported data structures, nested folders etc.)"
            )
            try:
                vect = _open_vector(gpd_vect_path, **kwargs)
            except Exception:
                # Force set CRS to empty vector
                vect.set_crs(EPSG_4326, inplace=True, allow_override=True)

    return vect


def ogr2gpkg(
    vector_path: AnyPathStrType,
    out_dir: AnyPathStrType,
    arch_vect_path: str | None = None,
) -> str:
    """
    Wrapper of ogr2ogr function, converting the input vector to GPKG.

    Args:
        vector_path (:any:`AnyPathStrType`): Path to vector to read. In case of archive, path to the archive.
        out_dir (:any:`AnyPathStrType`): Output directory
        arch_vect_path: If archived vector, path to the vector file inside the archive (from the root of the archive)

    Returns:
        str: Converted file

    Example:
        >>> # Needs ogr2ogr in PATH
        >>> ogr2gpkg("vector.shp", "out_dir")  # doctest: +SKIP
        'out_dir/vector.gpkg'
    """
    assert shutil.which("ogr2ogr")  # Needs ogr2ogr here

    # Convert to strings to make it work with CLI
    vector_path = AnyPath(vector_path)

    # Download cloud paths to work with zipfile/tarfile/ogr2ogr
    tmp_dir = None
    if path.is_cloud_path(vector_path):
        tmp_dir = tempfile.TemporaryDirectory()
        vector_path = s3.download(vector_path, Path(tmp_dir.name) / vector_path.name)

    try:
        # archived vector_path are extracted in a tmp folder
        if vector_path.suffix == ".zip":
            with zipfile.ZipFile(str(vector_path), "r") as zip_ds:
                zip_ds.extract(arch_vect_path, out_dir)  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]
            vect_path = os.path.join(str(out_dir), arch_vect_path)  # type: ignore[arg-type] # ty: ignore[no-matching-overload]
        elif vector_path.suffix == ".tar":
            with tarfile.open(str(vector_path), "r") as tar_ds:
                tar_ds.extract(arch_vect_path, out_dir)  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]
            vect_path = os.path.join(str(out_dir), arch_vect_path)  # type: ignore[arg-type] # ty: ignore[no-matching-overload]
        else:
            vect_path = str(vector_path)

        vect_path_gpkg = os.path.join(
            str(out_dir),
            os.path.basename(vect_path).replace(path.get_ext(vect_path), ".gpkg"),
        )
        cmd_line = [
            "ogr2ogr",
            "-skipfailures",
            "-fieldTypeToString DateTime",  # Disable warning
            "-f GPKG",
            strings.to_cmd_string(vect_path_gpkg),  # dst
            strings.to_cmd_string(vect_path),  # src
        ]
        try:
            misc.run_cli(cmd_line)
        except RuntimeError as ex:  # pragma: no cover
            raise RuntimeError(f"Something went wrong with ogr2ogr: {ex}") from ex
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    return vect_path_gpkg


@contextmanager
def utm_crs(gdf: gpd.GeoDataFrame) -> Generator[gpd.GeoDataFrame]:
    """
    Temporarily change the CRS of a vector, i.e. when computing area-based
    statistics or features (e.g. the centroid) that need a meter-based CRS.

    WARNING:
        The modifications (other than the CRS) on the yielded :class:`geopandas:geopandas.GeoDataFrame` will be kept!

    Args:
        gdf (gpd.GeoDataFrame): GeoDataFrame to convert

    Example:
        >>> geodf = get_geodf(Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]), crs=WGS84)
        >>> geodf.crs.to_epsg()
        4326
        >>> with utm_crs(geodf) as utm_gdf:
        ...     utm_gdf["area"] = utm_gdf.geometry.area  # in square meters
        ...     utm_gdf.crs.is_projected
        True
        >>> geodf.crs.to_epsg()  # CRS is restored, other modifications kept
        4326
        >>> "area" in geodf.columns
        True
    """
    src_crs = None
    if not gdf.crs.is_projected:
        src_crs = gdf.crs
        gdf.to_crs(gdf.estimate_utm_crs(), inplace=True)
    try:
        yield gdf
    finally:
        if src_crs is not None:
            gdf.to_crs(src_crs, inplace=True)
