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
Raster tools

You can use this only if you have installed sertit[full] or sertit[geo]

Functions that are not lazy yet:
- vectorize -> get_valid_vector -> get_footprint
- sieve
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
from collections.abc import Callable
from functools import wraps
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import xarray as xr

try:
    import geopandas as gpd
    from shapely.geometry.base import BaseGeometry
except ModuleNotFoundError as ex:  # pragma: no cover
    raise ModuleNotFoundError(
        "Please install 'geopandas' to use the 'rasters' package."
    ) from ex

# rasterio is checked before geoutils: geoutils itself imports
# rasterio, so when rasterio is missing the geoutils import fails
# too, and the more direct dependency should be reported.
try:
    from rasterio import CRS
    from rasterio.enums import Resampling
    from rasterio.windows import Window
except ModuleNotFoundError as ex:  # pragma: no cover
    raise ModuleNotFoundError(
        "Please install 'rasterio' to use the 'rasters' package."
    ) from ex

try:
    import geoutils as gu
except ModuleNotFoundError as ex:  # pragma: no cover
    raise ModuleNotFoundError(
        "Please install 'geoutils' to use the 'rasters' package."
    ) from ex


from sertit import (
    AnyPath,
    dask,
    geometry,
    logs,
    misc,
    os_utils,
    path,
    perf,
    s3,
    strings,
    utils,
    vectors,
    xml,
)
from sertit.types import (
    AnyPathStrType,
    AnyPathType,
    AnyRasterType,
    AnyVectorType,
    AnyXrDataStructure,
    is_iterable,
)
from sertit.vectors import EPSG_4326

if TYPE_CHECKING:
    try:
        from dask.array import Array as da_array
    except ModuleNotFoundError:
        da_array = Any


MAX_CORES: Final[int] = perf.MAX_CORES
LOGGER: Final[logging.Logger] = logging.getLogger(logs.SU_NAME)

# NODATAs
UINT8_NODATA = 255
""" :code:`uint8` nodata """

INT8_NODATA = -128
""" :code:`int8` nodata """

UINT16_NODATA = 65535
""" :code:`uint16` nodata """

FLOAT_NODATA = -9999
""" :code:`float` nodata """

DEG_LAT_TO_M = 111_120.0
DEG_2_RAD = np.pi / 180.0

# https://wiki.openstreetmap.org/wiki/Precision_of_coordinates#Precision_of_latitudes


def get_nodata_value_from_dtype(dtype: str | np.dtype | type) -> float:
    """
    Get default nodata value from any given dtype.

    Args:
        dtype (str | np.dtype | type): Dtype for the wanted nodata. Best if numpy's dtype.

    Returns:
        float: Nodata value

    Example:
        >>> get_nodata_value_from_dtype("uint8")
        255

        >>> get_nodata_value_from_dtype("uint16")
        65535

        >>> get_nodata_value_from_dtype("int8")
        -128

        >>> get_nodata_value_from_dtype("float")
        -9999
    """
    dtype = np.dtype(dtype)

    if dtype == np.uint8:
        nodata = UINT8_NODATA
    elif dtype == np.int8:
        nodata = INT8_NODATA
    elif dtype in [np.uint16, np.uint32, np.int32, np.int64, np.uint64]:
        nodata = UINT16_NODATA
    elif dtype in [np.int16, np.float32, np.float64]:
        nodata = FLOAT_NODATA
    else:
        LOGGER.warning(f"Not recognized dtype: {dtype}. Setting -9999 by default.")
        nodata = FLOAT_NODATA

    return nodata


def bigtiff_value(arr: Any) -> str:
    """
    Returns :code:`YES` if array is larger than 4 GB, :code:`IF_NEEDED` otherwise.

    Args:
        arr (Any): Numpy array or xarray

    Returns:
        str: YES or IF_NEEDED

    Example:
        >>> bigtiff_value(np.zeros((10, 10), dtype="uint8"))
        'IF_NEEDED'
        >>> # Simulate an array larger than 4 GB (without allocating it)
        >>> class _BigArray:
        ...     size = 2**33
        ...     itemsize = 1
        >>> bigtiff_value(_BigArray())
        'YES'
    """
    try:
        itemsize = arr.itemsize
    except AttributeError:
        itemsize = arr.data.itemsize

    # Check size
    bigtiff = "YES" if arr.size * itemsize / 1024 / 1024 / 1024 > 4 else "IF_NEEDED"

    return bigtiff


def any_raster_to_xr_ds(function: Callable[..., Any]) -> Callable[..., Any]:
    """
    Allows a function to ingest AnyRasterType and convert it into a :class:`xarray:xarray.DataArray`:

    - a path (:code:`Path`, :code:`UPath` or :code:`str`)
    - a :code:`xarray.Dataset` or a :code:`xarray.DataArray`
    - a :code:`rasterio.DatasetWriter` or :code:`rasterio.DatasetReader`
    - :code:`rasterio` dataset after reading, its array and metadata: (np.ndarray, dict)

    Args:
        function (Callable): Function to decorate

    Returns:
        Callable: decorated function

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>>
        >>> # Create mock function
        >>> @any_raster_to_xr_ds
        ... def fct(ds):
        ...     return read(ds)
        >>>
        >>> # Test the two ways
        >>> read1 = fct(raster_path)
        >>> with rasterio.open(str(raster_path)) as ds:
        ...     read2 = fct(ds)
        >>>
        >>> # Test
        >>> read1.equals(read2)
        True
    """

    @wraps(function)
    def wrapper(any_raster_type: AnyRasterType, *args, **kwargs) -> Any:
        """
        Path or dataset wrapper
        Args:
            any_raster_type (:any:`AnyRasterType`): Raster path or its dataset
            *args: args
            **kwargs: kwargs

        Returns:
            Any: regular output
        """
        if any_raster_type is None:
            raise ValueError("'any_raster_type' shouldn't be None!")

        chunks = kwargs.get("chunks", dask.get_default_chunks())

        # By default, try with the read fct: this fct returns the xr data structure as is and manages other input types such as tuple, rasterio datasets, paths...
        try:
            out = function(
                read(any_raster_type, chunks=chunks),
                *args,
                **kwargs,
            )
        except Exception as exc:
            # Try on every DataArray of the Dataset
            # TODO: handle DataTrees?
            if isinstance(any_raster_type, xr.Dataset):
                try:
                    xds_dict = {}
                    convert_to_xdataset = False
                    for var in any_raster_type.data_vars:
                        xds_dict[var] = function(any_raster_type[var], *args, **kwargs)
                        if isinstance(xds_dict[var], xr.DataArray):
                            convert_to_xdataset = True

                    # Convert in dataset if we have DataArrays, else keep the dict
                    out = xr.Dataset(xds_dict) if convert_to_xdataset else xds_dict
                except Exception as ex:  # pragma: no cover
                    raise TypeError("Function not available for xarray.Dataset") from ex
            else:  # pragma: no cover
                raise exc

        return out

    return wrapper


# Is lazy
@dask.guard_compute(max_computes=0)
@any_raster_to_xr_ds
def rasterize(
    xda: xr.DataArray,
    vector: AnyVectorType,
    value_field: str | None = None,
    default_nodata: int = 0,
    default_value: int = 1,
    name: str | None = None,
    **kwargs: Any,
) -> AnyXrDataStructure:
    """
    Rasterize a vector onto a raster, following the raster's extent, resolution and CRS.

    Use :code:`value_field` to burn the values of a given vector field onto the raster.
    If set to :code:`None`, the raster is filled with :code:`default_value` (i.e. binary).

    Args:
        xda (xr.DataArray): Path to the raster or a rasterio dataset or a :class:`xarray:xarray.DataArray`, used as base for the vector's rasterization data (shape, etc.)
        vector (:any:`AnyVectorType`): Vector to be rasterized
        value_field (str): Field of the vector with the values to be burnt on the raster (should be scalars). If left to None, the raster will be binary.
        default_nodata (int): Default nodata of the raster (outside the vector in the raster extent)
        default_value (int): Used as value for all geometries, if ``value_field`` not provided
        name (str): Name to give to the raster
    Returns:
        AnyXrDataStructure: Rasterized vector

    Example:
        >>> import tempfile
        >>> import geopandas as gpd
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> from shapely.geometry import box
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326", nodata=0,
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>> aoi = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2)], crs="EPSG:4326")
        >>> rasterized = rasterize(raster_path, aoi, default_value=1)
        >>> float(np.sum(rasterized.data.compute()))
        4.0
    """
    vector = vectors.read(vector, crs=xda.rio.crs)

    # Manage vector values
    value = vector[value_field] if value_field else default_value

    # Manage nodata
    nodata = kwargs.pop("nodata") if "nodata" in kwargs else xda.rst.nodata

    if nodata is None:
        nodata = default_nodata

    if not name:
        try:
            name = f"Rasterized {vector.name}"
        except AttributeError:
            name = "Rasterized vector"

    # Rasterize vector
    rasterized_xds = vector.vct.rasterize(
        ref=xda,
        in_value=value,
        out_value=nodata,
        nodata=nodata,
        out_dtype=xda.rst.dtype,
        all_touched=kwargs.get("all_touched", True),
        dask=dask.is_chunked(xda),
        **kwargs,
    )
    rasterized_xds.attrs["long_name"] = name

    return rasterized_xds


def _works_on_xds(function):
    """"""

    @wraps(function)
    def wrapper(xds: AnyRasterType, *_args, **_kwargs):
        """S3 environment wrapper"""
        if isinstance(xds, xr.Dataset):
            vect = {}
            for key, xda in xds.items():
                vect[key] = function(xda, *_args, **_kwargs)

            return vect
        else:
            return function(xds, *_args, **_kwargs)

    return wrapper


# Is not lazy yet in GeoUtils
@dask.guard_compute(max_computes=1)
@any_raster_to_xr_ds
@_works_on_xds
def vectorize(
    xda: xr.DataArray,
    values: int | list[Any] | tuple[int, int] | None = None,
    keep_values: bool = True,
    dissolve: bool = False,
    default_nodata: int = 0,
) -> gpd.GeoDataFrame:
    """
    Vectorize a raster into class polygons.

    When :code:`dissolve` is :code:`False`, it returns a :class:`geopandas:geopandas.GeoDataFrame` with one geometry per
    cluster of identical pixel value, the value being stored as an attribute. When
    :code:`dissolve` is :code:`True`, all polygons are merged into a single one.

    Warning:
        This function is not lazy yet: with chunked (dask) data the raster is computed before
        being vectorized. The number of polygons to build also drives the computing time,
        so be careful on large rasters.

    Args:
        xda (:any:`AnyRasterType`): Path to the raster or a rasterio dataset or a xarray
        values (int | list[Any] | tuple[int, int] | None): A number, a list or one-dimensional array of discrete values, a two-number tuple
            for an inclusive (minimum, maximum) range, or "None" (the default) for every valid value.
        keep_values (bool): If True, keep the given values; if False, discard them and keep the others.
        dissolve (bool): Dissolve all the polygons into one. Only used when :code:`values` is given.
        default_nodata (int): Default nodata value to use when the raster has none.

    Returns:
        gpd.GeoDataFrame: Vector with the raster values (unless :code:`dissolve` is set)

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326", nodata=0,
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>> vec = vectorize(raster_path)
        >>> vec.columns.tolist()
        ['id', 'geometry', 'raster_value']
        >>> sorted(vec.raster_value)
        [1.0, 2.0]
    """
    if dask.is_chunked(xda):
        LOGGER.warning("'vectorize' function is not lazy yet. Computing the raster.")
        xda = xda.compute()

    # Handle all types of values
    # For now, geoutils doesn't handle a list of values
    target_values: Any
    if values is not None:
        # We want to keep the values given as input
        if keep_values:
            target_values = values

        # We want to discard the values given as input
        else:
            if not is_iterable(values):
                values = (values,)  # type: ignore[assignment] # ty: ignore[invalid-assignment] (1-element tuple for the membership check below)

            target_values = [
                i
                for i in np.unique(xda.data)
                if (i not in values) and (not np.isnan(i))  # type: ignore[operator] # ty: ignore[unsupported-operator]
            ]
    else:
        target_values = "all"

    LOGGER.debug(f"Vectorizing with {target_values=}")

    gdf = xda.rst.polygonize(target_values=target_values)

    # Return valid geometries
    gdf = geometry.make_valid(gdf)

    # Dissolve if needed
    if dissolve:
        gdf = gpd.GeoDataFrame(geometry=gdf.geometry, crs=gdf.crs).dissolve()

    return gdf


@any_raster_to_xr_ds
@_works_on_xds
def get_valid_vector(xda: xr.DataArray, default_nodata: int = 0) -> gpd.GeoDataFrame:
    """
    Get the valid data of a raster, returned as a vector.

    Pay attention that multiple polygons can be returned.
    If you want only the footprint of the raster, please use :py:func:`get_footprint`.

    Warning:
        With dask usage, this function is not lazy (yet) (it depends on :func:`vectorize`).

    Args:
        xda (:any:`AnyRasterType`): Path to the raster or a rasterio dataset or a xarray
        default_nodata (int): Default nodata value used when the raster has no nodata

    Returns:
        :class:`geopandas:geopandas.GeoDataFrame`: Vector of the valid data

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326", nodata=0,
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>> valid1 = get_valid_vector(raster_path)
        >>>
        >>> # or
        >>> with rasterio.open(str(raster_path)) as ds:
        ...     valid2 = get_valid_vector(ds)
        >>>
        >>> # Assert those two approaches give the same result
        >>> valid1.equals(valid2)
        True
    """
    return vectorize(xda, values=None, dissolve=True, default_nodata=default_nodata)


# Is lazy
@dask.guard_compute(max_computes=0)
@any_raster_to_xr_ds
def mask(
    xda: AnyXrDataStructure,
    shapes: gpd.GeoDataFrame | BaseGeometry | list[BaseGeometry],
    **kwargs: Any,
) -> AnyXrDataStructure:
    """
    Masking a dataset:
    setting nodata outside the given shapes, but without cropping the raster to the shapes extent.

    The original nodata is kept.

    Wraps geoutils' clipping feature so that any :code:`AnyRasterType` can be masked and the
    result returned as a :code:`xarray`.

    Args:
        xda (:any:`AnyRasterType`): Path to the raster or a rasterio dataset or a xarray
        shapes (gpd.GeoDataFrame | BaseGeometry | list[BaseGeometry]): Shapes with the same CRS as the dataset
            (except if a :code:`GeoDataFrame` is passed, in which case it will automatically be converted)
        **kwargs: Other :code:`geoutils.clip` options (only :code:`all_touched` is used);
            :code:`nodata` is deprecated and ignored

    Returns:
        AnyXrDataStructure: Masked array as a xarray

    Example:
        >>> import tempfile
        >>> import geopandas as gpd
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> from shapely.geometry import box
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326", nodata=0,
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>> shapes = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2)], crs="EPSG:4326")
        >>> masked = mask(raster_path, shapes)
        >>> # Outside the shape and on the nodata pixel: NaN
        >>> int(np.isnan(masked.data).sum())
        6
    """
    if "nodata" in kwargs:
        logs.deprecation_warning(
            "'nodata' is deprecated in 'mask': the argument is ignored and the original nodata is kept. "
            "Set the nodata value on the result if needed."
        )

    all_touched = kwargs.get("all_touched")

    return xda.copy(data=xda.rst.clip(shapes, all_touched=all_touched).data)


# Is lazy
@dask.guard_compute(max_computes=0)
@any_raster_to_xr_ds
def paint(
    xds: xr.DataArray,
    shapes: gpd.GeoDataFrame | BaseGeometry | list[BaseGeometry],
    value: int,
    invert: bool = False,
    **kwargs: Any,
) -> AnyXrDataStructure:
    """
    Painting a dataset: setting values inside the given shapes. To set outside the shape, set invert=True.
    Pay attention that this behavior is the opposite of the :code:`rasterio.mask` function.

    The original nodata is kept.
    This means if your shapes intersect the original nodata,
    the value of the pixel will be set to nodata rather than to the wanted value.

    Wraps geoutils' clipping feature (through :func:`mask`) so that any :code:`AnyRasterType`
    can be painted and the result returned as a :code:`xarray`.

    Args:
        xds (:any:`AnyRasterType`): Path to the raster or a rasterio dataset or a xarray
        shapes (gpd.GeoDataFrame | BaseGeometry | list[BaseGeometry]): Shapes with the same CRS as the dataset
            (except if a :code:`GeoDataFrame` is passed, in which case it will automatically be converted)
        value (int): Value to set on the shapes.
        invert (bool): If invert is True, set value outside the shapes.
        **kwargs: Other :code:`geoutils.clip` options (only :code:`all_touched` is used)

    Returns:
        AnyXrDataStructure: Painted array as a xarray

    Example:
        >>> import tempfile
        >>> import geopandas as gpd
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> from shapely.geometry import box
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326", nodata=0,
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>> shapes = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2)], crs="EPSG:4326")
        >>> painted = paint(raster_path, shapes, value=100)
        >>> # Inside the shape: painted (the array has a band dimension)
        >>> float(painted.data.compute()[0, 1, 1])
        100.0
        >>> # Outside the shape: original value kept
        >>> float(painted.data.compute()[0, 0, 0])
        1.0
    """
    # Fill na values in order to not interfere with the mask function
    nodata = xds.rst.nodata
    xds_fill = xds.fillna(nodata) if nodata is not None else xds

    # Use classic option
    arr = mask(xds_fill, shapes=shapes, **kwargs)
    if not invert:
        arr = xds_fill.where(np.isnan(arr))

    # Create and fill na values created by the mask to the wanted value
    painted_xds = xds.copy(data=arr)
    painted_xds = painted_xds.fillna(value)

    # Keep all attrs after fillna
    painted_xds.rio.update_attrs(xds.attrs, inplace=True)
    painted_xds.rio.update_encoding(xds.encoding, inplace=True)

    # Set back nodata to keep the original nodata
    if nodata is not None:
        painted_xds = set_nodata(painted_xds, nodata)

    # Convert back to xarray
    return painted_xds


# Is lazy
@dask.guard_compute(max_computes=0)
@any_raster_to_xr_ds
def crop(
    xds: AnyXrDataStructure,
    shapes: gpd.GeoDataFrame | BaseGeometry | list[BaseGeometry],
    **kwargs: Any,
) -> AnyXrDataStructure:
    """
    Cropping a dataset:
    setting nodata outside the given shapes AND cropping the raster to the shapes extent.

    Wraps geoutils' clipping feature (through :func:`mask`) so that any :code:`AnyRasterType`
    can be cropped and the result returned as a :code:`xarray`.

    Args:
        xds (:any:`AnyRasterType`): Path to the raster or a rasterio dataset or a xarray
        shapes (gpd.GeoDataFrame | BaseGeometry | list[BaseGeometry]): Shapes with the same CRS as the dataset
            (except if a :code:`GeoDataFrame` is passed, in which case it will automatically be converted)
        **kwargs: Other :code:`geoutils.clip` options (only :code:`all_touched` is used);
            :code:`nodata` is deprecated and ignored

    Returns:
        AnyXrDataStructure: Cropped array as a xarray

    Example:
        >>> import tempfile
        >>> import geopandas as gpd
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> from shapely.geometry import box
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326", nodata=0,
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>> shapes = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2)], crs="EPSG:4326")
        >>> cropped = crop(raster_path, shapes)
        >>> # Cropped to the shape extent, nodata set outside
        >>> cropped.rst.shape
        (2, 2)
    """
    if "nodata" in kwargs:
        logs.deprecation_warning(
            "'nodata' is deprecated in 'crop': the argument is ignored and the raster's own nodata is kept. "
            "Set the nodata value on the result if needed."
        )

    all_touched = kwargs.get("all_touched")
    crop_xda = xds.rst.clip(mask=shapes, all_touched=all_touched).rst.crop(shapes)
    crop_xda = set_metadata(crop_xda, xds)
    return crop_xda


def __read__any_raster(
    function: Callable[..., Any],
) -> Callable[..., Any]:
    """
    Normalize the input of a raster reading function from AnyRasterType:

    - :code:`rasterio` dataset after reading, its array and metadata: (np.ndarray, dict), converted to xarray
    - a :code:`xarray` object, returned as is
    - a path (:code:`Path`, :code:`UPath` or :code:`str`) or a :code:`rasterio` dataset, passed to the
      decorated function that opens it with :code:`geoutils.open_raster` (:code:`UPath` objects go
      through fsspec with the storage options they carry, strings through GDAL)

    Args:
        function (Callable): Function to decorate

    Returns:
        Callable: decorated function

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>>
        >>> # Create mock function
        >>> @__read__any_raster
        ... def fct(raster):
        ...     return read(raster)
        >>>
        >>> # Test the two ways
        >>> read1 = fct(raster_path)
        >>> with rasterio.open(str(raster_path)) as ds:
        ...     read2 = fct(ds)
        >>>
        >>> # Test
        >>> read1.equals(read2)
        True
    """

    @wraps(function)
    def wrapper(any_raster_type: AnyRasterType, *args, **kwargs) -> Any:
        """
        any_raster wrapper
        Args:
            any_raster_type (:any:`AnyRasterType`): Raster path, dataset, array + metadata or xarray
            *args: args
            **kwargs: kwargs

        Returns:
            Any: regular output
        """
        # Input is a tuple: we consider it's composed of an output of rasterio.read function, a numpy array and a metadata dict
        if isinstance(any_raster_type, tuple):
            try:
                arr, meta = any_raster_type
                assert isinstance(arr, np.ndarray)
                assert isinstance(meta, dict)
            except (ValueError, AssertionError) as exc:
                raise TypeError(
                    "Input tuple should be composed of a numpy array of your data and the corresponding metadata dictionary, is rasterio's sense."
                ) from exc

            from geoutils import DataArrayRasterAccessor

            if arr.ndim == 2:
                arr = np.expand_dims(arr, 0)
            out = DataArrayRasterAccessor.from_array(
                arr,
                transform=meta["transform"],
                crs=meta["crs"],
                nodata=meta["nodata"],
                squeeze=False,
            )

        # Return given xarray object as is
        elif isinstance(any_raster_type, (xr.DataArray, xr.Dataset)):
            out = any_raster_type

        # Paths and rasterio datasets are passed to the function, which opens them with geoutils
        else:
            out = function(any_raster_type, *args, **kwargs)
        return out

    return wrapper


def get_new_shape(
    src_width,
    src_height,
    src_res,
    resolution: float
    | tuple[float | None, float | None]
    | list[float | None]
    | None = None,
    size: tuple[int, int] | list[int] | None = None,
) -> tuple[int, int]:
    """
    Get the new shape (height, width) of a resampled raster.

    :code:`size` overrides :code:`resolution` when both are given.

    Args:
        src_width (int): Width of the source raster, in pixels.
        src_height (int): Height of the source raster, in pixels.
        src_res (tuple): Resolution of the source raster (X, Y).
        resolution (float | tuple[float | None, float | None] | list[float | None] | None): Resolution of the wanted band, in the source resolution unit (X, Y).
        size (tuple[int, int] | list[int] | None): Size of the array (width, height). Overrides :code:`resolution`.

    Returns:
        tuple[int, int]: New height and new width.

    Example:
        >>> # Half the resolution: twice the size
        >>> get_new_shape(src_width=100, src_height=50, src_res=(1, 1), resolution=0.5)
        (100, 200)
        >>> # A given size (width, height) overrides the resolution
        >>> get_new_shape(src_width=100, src_height=50, src_res=(1, 1), size=(200, 100))
        (100, 200)
        >>> # By default, keep the original shape
        >>> get_new_shape(src_width=100, src_height=50, src_res=(1, 1))
        (50, 100)
    """

    def _get_new_dim(dim: int, res_old: float, res_new: float) -> int:
        """
        Get the new dimension in pixels.

        GeoUtils takes the downsample factor as a scalar with the definition downsample = new / old resolution.
        i.e. downsample = 2 on a 10m raster means "give me the raster at a 20m resolution"
        -> downsample = new_res / old_res = 20 / 10 = 2

        Args:
            dim (int): Old dimension
            res_old (float): Old resolution
            res_new (float): New resolution

        Returns:
            int: New dimension
        """
        new_dim = int(np.round(dim * res_old / res_new))
        return new_dim

    # By default keep original shape
    new_height = src_height
    new_width = src_width

    # Compute new shape
    if size is not None:
        try:
            if new_height == size[1] and new_width == size[0]:
                pass
            else:
                new_height = size[1]
                new_width = size[0]
        except (TypeError, KeyError) as exc:
            raise ValueError(
                f"Size should be None or a 2 digits iterable: {size}"
            ) from exc
    elif resolution is not None:
        if isinstance(resolution, (int, float)):
            new_height = _get_new_dim(new_height, src_res[1], resolution)
            new_width = _get_new_dim(new_width, src_res[0], resolution)
        else:
            try:
                if len(resolution) != 2:
                    raise ValueError(
                        "We should have a resolution for X and Y dimensions"
                    )

                if resolution[0] is not None:
                    new_width = _get_new_dim(new_width, src_res[0], resolution[0])

                if resolution[1] is not None:
                    new_height = _get_new_dim(new_height, src_res[1], resolution[1])
            except (TypeError, KeyError) as exc:
                raise ValueError(
                    f"Resolution should be None or a 2 digits iterable: {resolution}"
                ) from exc

    return new_height, new_width


def __handle_window(xda: AnyXrDataStructure, window) -> AnyXrDataStructure:
    if window is not None:
        if isinstance(window, Window):
            (row_start, row_stop), (col_start, col_stop) = window.toranges()
            # Bounding box based on indices of the raster array (colmin, rowmin, colmax, rowmax).
            xda = xda.rst.icrop((col_start, row_start, col_stop, row_stop))
        else:
            if path.is_path(window):
                window = vectors.read(window)

            if isinstance(window, gpd.GeoDataFrame):
                # Intersect the window with the raster extent before converting the window to its total bounds, otherwise it can produce border effects
                bounds = (
                    window.to_crs(xda.rst.crs)
                    .overlay(get_extent(xda), how="intersection")
                    .total_bounds
                )
            else:
                bounds = window
            xda = xda.rst.crop(tuple(bounds))
    return xda


def __handle_indexes(xda: AnyXrDataStructure, indexes) -> AnyXrDataStructure:
    if indexes is not None:
        if not isinstance(indexes, list):
            indexes = [indexes]

        # Open only wanted bands
        if 0 in indexes:
            raise ValueError("Indexes should start at 1.")

        ok_indexes = np.isin(indexes, xda.band)
        if any(~ok_indexes):
            LOGGER.warning(
                f"Non-available index: {[idx for i, idx in enumerate(indexes) if not ok_indexes[i]]} for {xda.name}"
            )

        xda = xda.isel(
            band=[idx - 1 for ok, idx in zip(ok_indexes, indexes, strict=True) if ok]
        )

        with contextlib.suppress(AttributeError):
            # Set new long name: Bands nb are idx + 1
            xda.long_name = tuple(
                name for i, name in enumerate(xda.long_name) if i + 1 in indexes
            )

    return xda


def __handle_reproj(
    xda: AnyXrDataStructure, resolution, size, resampling, chunks
) -> AnyXrDataStructure:
    # Manage dst fixed size
    LOGGER.debug("Forcing the correct shape or resolution by reprojecting the data.")
    new_height, new_width = get_new_shape(
        src_width=xda.rst.width,
        src_height=xda.rst.height,
        src_res=xda.rst.res,
        resolution=resolution,
        size=size,
    )

    # Reproject raster to wanted resolution / size / resampling...
    xda = reproject(
        xda,
        shape=(new_height, new_width),
        resampling=resampling,
        dst_crs=xda.rst.crs,
        use_dask=chunks is not None,
    )

    return xda


def __handle_dtype(xda: AnyXrDataStructure, as_type) -> AnyXrDataStructure:
    if as_type:
        if np.dtype(as_type).kind in "ui":
            LOGGER.warning(
                "You asked for integer arrays. Please note that this kind of dtypes is not handled by GeoUtils and may fail silently."
            )
            xda = xda.fillna(xda.rst.nodata)
        xda = xda.astype(as_type)

    return xda


@__read__any_raster
def read(
    ds: AnyRasterType,
    resolution: float
    | tuple[float | None, float | None]
    | list[float | None]
    | None = None,
    shape: tuple[int, int] | list[int] | None = None,
    window: Any | None = None,
    resampling: Resampling = Resampling.nearest,
    masked: bool = True,
    indexes: int | list[int] | None = None,
    as_type: str | np.dtype | None = None,
    **kwargs: Any,
) -> AnyXrDataStructure:
    """
    Read a raster dataset from:

    - :code:`xarray` (compatibility issues)
    - :code:`rasterio.Dataset`
    - :code:`rasterio` opened data (array, metadata)
    - a path.

    The resolution can be provided (in dataset unit) as:

    - a tuple or a list of (X, Y) resolutions
    - a float, in which case X resolution = Y resolution
    - None, in which case the dataset resolution will be used

    Uses `geoutils.open_raster <https://geoutils.readthedocs.io/en/latest/gen_modules/geoutils.open_raster.html>`_.
    Cloud :code:`UPath` objects are read through fsspec with the storage options
    they carry, while :code:`str` and :code:`rasterio.Dataset` inputs (reopened from
    their file name) go through GDAL. For cloud inputs, the :code:`source` encoding
    is set to the full URI.

    Args:
        ds (:any:`AnyRasterType`): Path to the raster or a rasterio dataset or a xarray
        resolution (float | tuple[float | None, float | None] | list[float | None] | None): Resolution of the wanted band, in dataset resolution unit (X, Y)
        shape (tuple[int, int] | list[int] | None): Size of the array (height, width). Overrides resolution.
        window (Any): Anything that can be returned as a window (i.e. path, gpd.GeoPandas, Iterable, rasterio.Window...).
            In case of an iterable, assumption is made it corresponds to geographic bounds.
            For pixel, please provide a rasterio.Window directly.
        resampling (Resampling): :class:`rasterio:rasterio.enums.Resampling` method
        masked (bool): Get a masked array
        indexes (int | list[int] | None): Indexes of the band to load. Load the whole array if None. Starts at 1 like GDAL.
        as_type (str | np.dtype | None): Type in which to load the array
        **kwargs: Optional keyword arguments to pass into :code:`geoutils.open_raster` (i.e. :code:`chunks`).
            Options unsupported by the engine are handled by it (e.g. warned by GDAL).

    Returns:
        AnyXrDataStructure: Masked xarray corresponding to the raster data and its metadata

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326", nodata=0,
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>> xds1 = read(raster_path)
        >>>
        >>> # or
        >>> with rasterio.open(str(raster_path)) as ds:
        ...     xds2 = read(ds)
        >>>
        >>> # Assert those two approaches give the same result
        >>> xds1.equals(xds2)
        True
    """
    if "size" in kwargs:
        logs.deprecation_warning(
            "'size' (width, height) is deprecated. Use 'shape' instead ((rst/rio.height, rst/rio.width), or rst/rio.shape)."
        )
        shape = kwargs.pop("size")

    # Manage chunks
    chunks = kwargs.pop("chunks", dask.get_default_chunks())

    # By default, give the downsampling
    need_reproj = False
    downsample: Any = 1
    if resampling is not None and shape is not None:
        LOGGER.warning(
            f"'resolution' ({resolution}) is ignored in favour of 'shape' ({shape})"
        )

    if resampling == Resampling.nearest:
        if shape is not None:
            # height, width = shape
            downsample = {"shape": shape}
        elif resolution is not None:
            # GeoUtils handles X/Y resolution
            # xres, yres = _check_resolution(options["res"])
            downsample = {"res": resolution}
    else:
        need_reproj = True

    # Resolve what geoutils opens: paths are passed through as is (UPath objects go
    # through fsspec with the storage options they carry, strings through GDAL),
    # rasterio datasets are reopened from their file name
    if path.is_path(ds):
        path.warn_cloud_path_as_str(ds)
        raster_src: AnyPathStrType = ds  # ty: ignore[invalid-assignment]
    else:
        raster_src = str(ds.name)  # ty: ignore[missing-union-attribute]

    with contextlib.ExitStack() as es:
        try:
            xda = es.enter_context(
                gu.open_raster(
                    raster_src,  # ty: ignore[invalid-argument-type]
                    downsample=downsample,  # ty: ignore[invalid-argument-type]
                    data_name=path.get_filename(raster_src),
                    masked=masked,
                    squeeze=False,
                    chunks=chunks,
                    **kwargs,
                )
            )
        except ValueError:
            # Handle upsampling through reprojection (without assessing shape or resolution in the first place)
            # -> downsample is only for downsampling
            need_reproj = True
            xda = es.enter_context(
                gu.open_raster(
                    raster_src,  # ty: ignore[invalid-argument-type]
                    data_name=path.get_filename(raster_src),
                    masked=masked,
                    squeeze=False,
                    chunks=chunks,
                    **kwargs,
                )
            )

        # Handle window
        xda = __handle_window(xda, window)

        # Handle indexes
        xda = __handle_indexes(xda, indexes)

        # Reproject raster if needed
        if need_reproj:
            xda = __handle_reproj(xda, resolution, shape, resampling, chunks)

        # Convert to dst dtype if needed
        xda = __handle_dtype(xda, as_type)

        # The fsspec channel reports cloud sources without their scheme (e.g., "bucket/key"
        # instead of "s3://bucket/key"): restore the full URI, keeping an eventual WarpedVRT
        # wrapper, so the encoding stays consistent with string and rasterio dataset inputs
        if path.is_path(ds) and path.is_cloud_path(ds):  # ty: ignore[invalid-argument-type]
            src = xda.encoding.get("source")
            if isinstance(src, str):
                prefix, suffix = "", ""
                if src.startswith("WarpedVRT(") and src.endswith(")"):
                    prefix, suffix = "WarpedVRT(", ")"
                    src = src[len(prefix) : -1]
                if "://" not in src:
                    xda.encoding["source"] = f"{prefix}{ds}{suffix}"

    return xda


def __save_cog_with_dask(
    xds: AnyXrDataStructure, nodata, dtype, output_path, compute, kwargs
):
    from odc.geo import cog, xr  # noqa

    # Fill the nodata to the destination value (instead of NaN)
    # Convert to the wanted dtype
    # Set the nodata value in the array
    xds = xds.fillna(nodata).astype(dtype).rio.set_nodata(nodata, inplace=False)

    # Set nodata also for odc, otherwise it can throw an overflow error
    xds.odc.nodata = nodata

    # Save the COG as a delayed object
    delayed = cog.save_cog_with_dask(
        xds,  # type: ignore[arg-type]
        str(output_path),
        **kwargs,
    )

    # Compute the delayed object if needed
    if compute:
        LOGGER.debug(
            f"Writing your COG '{path.get_filename(output_path)}' with Dask (h: {xds.rst.height} x w: {xds.rst.width})."
        )
        delayed.compute(optimize_graph=True)

    return delayed


@any_raster_to_xr_ds
def write(
    xds: AnyXrDataStructure,
    output_path: AnyPathStrType | None = None,
    tags: dict[str, Any] | None = None,
    write_cogs_with_dask: bool = True,
    compute: bool = True,
    **kwargs: Any,
) -> Any:
    """
    Write raster to disk.

    The file is written with geoutils' :code:`to_file`, and its metadata are created from the
    :code:`xarray` metadata (i.e. width, height, count, type...).
    The driver is :code:`GTiff` by default, and no nodata value is provided.
    The file will be compressed if the raster is a mask (saved as uint8).

    If not overwritten, sets the nodata according to :code:`dtype`:

    - :code:`uint8`: 255
    - :code:`int8`: -128
    - :code:`uint16`, :code:`uint32`, :code:`int32`, :code:`int64`, :code:`uint64`, :code:`int`: 65535
    - :code:`int16`, :code:`float32`, :code:`float64`, :code:`float128`, :code:`float`: -9999

    Default parameters

    - Compress with the :code:`LZW` option by default. To disable it, add the :code:`compress=None` parameter.
    - :code:`predictor` set to ``3`` for float data, to ``2`` for integer data by default. To disable it, add the :code:`predictor=None` parameter.
    - :code:`tiled` set to ``True`` by default.
    - :code:`driver` is :code:`GTiff` by default. BigTiff option is set according to the estimated output weight

    Warning:
        With dask usage, this function is not lazy by default. Use :code:`compute=False` with a delayed return.

    Args:
        xds (:any:`AnyXrDataStructure`): Path to the raster or a rasterio dataset or a xarray
        output_path (:any:`AnyPathStrType`): Path where to save it (directories should be existing)
        tags (dict[str, Any]): Tags that will be written in your file
        write_cogs_with_dask (bool): If odc-geo and imagecodecs are installed, write your COGs with Dask.
            Otherwise, the array will be loaded into memory before writing it on disk (and can cause MemoryErrors). Only used with chunked data.
        compute (bool): If True (default) and data is a dask array, then compute and save the data immediately.
            If False, return a dask :class:`dask:dask.delayed.Delayed` object. Call ".compute()" on the Delayed object to compute the result later.
            Call ``dask.compute(delayed1, delayed2)`` to save multiple delayed files at once. Only useful with chunked data.
        **kwargs: Overloading metadata, i.e. :code:`nodata=255` or :code:`dtype=np.uint8`.
            Other arguments are passed to :code:`to_file` (i.e. :code:`compress` or :code:`tiled`)
            and then as creation options to the GDAL driver
            (which will warn about the ones it doesn't support).

    Returns:
        Any: A dask Delayed object if :code:`compute=False` and the data is chunked, otherwise :code:`None`

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326", nodata=0,
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>>
        >>> # Read raster
        >>> xds = read(raster_path)
        >>>
        >>> # Rewrite it
        >>> raster_out = AnyPath(tmp_dir.name) / "raster_out.tif"
        >>> write(xds, raster_out)
        >>> raster_out.exists()
        True
    """
    delayed = None
    use_dask = dask.is_chunked(xds)
    compute = compute and use_dask

    # Prune empty kwargs to avoid throwing GDAL warnings/errors
    kwargs = {k: v for k, v in kwargs.items() if v is not None}

    # Manage dtype
    dtype = np.dtype(kwargs.get("dtype", xds.encoding.get("dtype", xds.dtype)))
    xds.encoding["dtype"] = dtype.name
    kwargs["dtype"] = dtype

    # Write nodata
    nodata = kwargs.pop("nodata", get_nodata_value_from_dtype(dtype))
    # TODO: https://github.com/GlacioHack/geoutils/issues/1021
    xds.rst.set_nodata(nodata)
    kwargs["nodata"] = nodata

    # Bigtiff if needed
    bigtiff = bigtiff_value(xds)

    # Force GTiff by default
    kwargs["driver"] = kwargs.get("driver", "GTiff")

    # Manage COGs or other drivers attributes
    is_cog = kwargs["driver"] == "COG"
    is_gtiff = kwargs["driver"] == "GTiff"
    is_zarr = kwargs["driver"] == "Zarr"

    if is_cog:
        kwargs.pop("tiled", None)

        # Default compression to deflate for COGs
        kwargs["compress"] = kwargs.get("compress", "deflate")

        if dtype == np.int8:  # pragma: no cover
            LOGGER.warning(
                "For some reason, it is impossible to write int8 COGs. "
                "Your data will be converted to uint8. "
                "In case of casting issues (i.e. negative values), please save it to int16."
            )
    elif is_zarr:
        # Get default client's lock
        kwargs["lock"] = kwargs.get("lock", dask.get_dask_lock("rio"))
        kwargs["compress"] = kwargs.get("compress", "zstd")
        kwargs["tiled"] = kwargs.get("tiled", True)
    else:
        # Get default client's lock
        kwargs["lock"] = kwargs.get("lock", dask.get_dask_lock("rio"))

        # Set tiles by default
        kwargs["tiled"] = kwargs.get("tiled", True)

        # Default compression to LZW
        if is_gtiff:
            kwargs["compress"] = kwargs.get("compress", "lzw")
        # Else, don't set any default compression

    # Manage predictors according to dtype and compression
    if (
        not is_zarr
        and kwargs.get("compress", "").lower() in ["lzw", "deflate", "zstd"]
        and "predictor" not in kwargs
    ):
        if dtype.kind == "f":
            kwargs["predictor"] = "3"
        else:
            kwargs["predictor"] = "2"

    # -- Write --
    is_written = False

    # Write COGs
    blocksize = None
    if is_cog:
        blocksize = 128 if (xds.rst.height < 1000 or xds.rst.width < 1000) else 512

        if use_dask and write_cogs_with_dask:
            try:
                # Filter out and convert kwargs to avoid any error
                da_kwargs = {
                    "stats": np.dtype(dtype).itemsize >= 4,
                    # Other default arguments
                    "compression": kwargs["compress"].upper(),
                    "level": kwargs.get("level"),
                    "compressionargs": kwargs.get("compressionargs"),
                    "overview_resampling": kwargs.get("overview_resampling", "nearest"),
                }

                # Cannot give a None blockwise to "save_cog_with_dask"
                if blocksize is not None:
                    da_kwargs["blocksize"] = blocksize

                predictor = kwargs.get("predictor")
                if predictor is not None:
                    da_kwargs["predictor"] = int(predictor)

                # Write cog on disk
                try:
                    try:
                        delayed = __save_cog_with_dask(
                            xds, nodata, dtype, output_path, compute, da_kwargs
                        )
                    except Exception:
                        # Remove computing statistics for some problematic (for now) dtypes (we need the ability to cast 999999 inside it)
                        # OverflowError: Python integer 999999 out of bounds for xxx
                        # https://github.com/opendatacube/odc-geo/issues/189#issuecomment-2513450481
                        da_kwargs["stats"] = False
                        delayed = __save_cog_with_dask(
                            xds, nodata, dtype, output_path, compute, da_kwargs
                        )

                    is_written = True
                except SystemError:
                    # Sometimes, some weird multithread errors happen
                    # SystemError: Objects/tupleobject.c:927: bad argument to internal function
                    is_written = False

            except (ModuleNotFoundError, KeyError):  # pragma: no cover
                # COGs cannot be written via dask via rioxarray for the moment
                LOGGER.debug(
                    "Loading raster in memory as COGs cannot be written with Dask via 'rioxarray' for the moment. "
                    "Please install 'odc-geo' and 'imagecodecs' for Dask handling."
                )

                xds = xds.load()
            except AttributeError:
                # Numpy array, not dask arrays
                pass
        else:
            LOGGER.debug(
                "Loading raster in memory as COG has been asked not to be written by Dask. Be careful about MemoryErrors!"
            )
            xds = xds.load()
            if blocksize is not None:
                kwargs["BLOCKSIZE"] = blocksize

        if not use_dask and not is_written:
            # Write with windows as we don't want to_raster to blow up the RAM (only if dask is not used)
            # Does nothing if writing with dask
            use_windowed = xds.rst.height * xds.rst.width > 20000 * 20000
            if use_windowed:
                LOGGER.debug(
                    f"Writing '{path.get_filename(output_path)}' big file (h: {xds.rst.height} x w: {xds.rst.width}) with rioxarray's 'windowed' method to avoid memory issues."  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]
                )
            kwargs["windowed"] = use_windowed

    # Default write on disk
    if not is_written:
        LOGGER.debug(
            f"Writing '{path.get_filename(output_path)}' (h: {xds.rst.height} x w: {xds.rst.width}) to disk."  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]
        )

        # WORKAROUND: Pop _FillValue attribute (if existing)
        if "_FillValue" in xds.attrs:  # pragma: no cover
            xds.attrs.pop("_FillValue")

        if not is_zarr:
            kwargs["BIGTIFF"] = bigtiff
            kwargs["NUM_THREADS"] = perf.get_max_cores()

        delayed = xds.rst.to_file(  # type: ignore[arg-type]
            str(output_path),
            tags=tags,
            compute=compute,
            **misc.remove_empty_values(kwargs),  # ty: ignore[invalid-argument-type]
        )
    return delayed


# Is lazy
@dask.guard_compute(max_computes=0)
def _collocate_dataarray(
    reference: xr.DataArray,
    other: xr.DataArray,
    resampling: Resampling = Resampling.nearest,
    **kwargs,
) -> xr.DataArray:
    if other.rst.shape == reference.rst.shape and other.rst.crs == reference.rst.crs:
        LOGGER.debug(
            "Collocating equivalent rasters by aligning the coordinates onto the reference's ones."
        )
        # Same rasters, but just a bit shifted max (i.e. error in float64 coordinates)
        # Should do this (but done anyway in the end)
        # collocated_xda = other.assign_coords(
        #     {
        #         "x": reference.x,
        #         "y": reference.y,
        #     }
        # )
        collocated_xda = other
    else:
        # Arguments reproject doesn't accept are handled by 'strip_kwargs'
        collocated_xda = other.rst.reproject(
            ref=reference,
            resampling=resampling,
            **kwargs,
        )

    return collocated_xda


# Is lazy
@utils.requires(("rioxarray", "geo"))
@dask.guard_compute(max_computes=0)
@misc.strip_kwargs
def collocate(
    reference: AnyXrDataStructure,
    other: AnyXrDataStructure,
    resampling: Resampling = Resampling.nearest,
    **kwargs: Any,
) -> AnyXrDataStructure:
    """
    Collocate two georeferenced arrays:
    forces the *other* raster to be exactly georeferenced onto the *reference* raster by reprojection.

    Args:
        reference (:any:`AnyXrDataStructure`): Reference xarray
        other (:any:`AnyXrDataStructure`): Other xarray
        resampling (:class:`rasterio:rasterio.enums.Resampling`): Resampling method
        **kwargs: Other arguments passed to :code:`reproject`
            Arguments it doesn't accept are warned and dropped

    Returns:
        AnyXrDataStructure: Collocated xarray

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> reference_path = AnyPath(tmp_dir.name) / "reference.tif"
        >>> other_path = AnyPath(tmp_dir.name) / "other.tif"
        >>> with rasterio.open(
        ...     str(reference_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>> with rasterio.open(
        ...     str(other_path), "w", driver="GTiff", dtype="uint8",
        ...     width=6, height=6, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 3, 0.5, 0.5),
        ... ) as out:
        ...     out.write(np.ones((6, 6), dtype="uint8"), 1)
        >>>
        >>> # Collocate the other to the reference
        >>> col_xds = collocate(read(reference_path), read(other_path), Resampling.bilinear)
        >>> col_xds.rst.shape
        (3, 3)
        >>>
        >>> # Write it
        >>> col_path = AnyPath(tmp_dir.name) / "collocated.tif"
        >>> write(col_xds, col_path)
        >>> col_path.exists()
        True
    """
    if isinstance(other, xr.DataArray):
        collocated_xds = _collocate_dataarray(
            reference=reference, other=other, resampling=resampling, **kwargs
        )
    else:
        # Code inspired by the 'reproject_match' code from RasterDataset
        collocated_xds = xr.Dataset(attrs=other.attrs)
        for var in other.rio.vars:
            # Get spatial dimensions from current array
            x_dim, y_dim = other[var].rio.x_dim, other[var].rio.y_dim

            if isinstance(reference, xr.DataArray):
                ref = reference
            else:
                # assert we have the same spatial dimensions in ref and other
                ref = reference[var].rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim)

            # Colocate dataarray by dataarray
            collocated_xds[var] = _collocate_dataarray(
                other=other[var].rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim),
                reference=ref,
                resampling=resampling,
                **kwargs,
            )
        collocated_xds = collocated_xds.rio.set_spatial_dims(
            x_dim=other.rio.x_dim, y_dim=other.rio.y_dim
        )

    # Assign directly the coordinates to correct tiny differences in coordinates due to float precision

    # From odc-geo
    STANDARD_SPATIAL_DIMS = [
        ("y", "x"),
        ("yc", "xc"),
        ("latitude", "longitude"),
        ("lat", "lon"),
    ]
    coord_dict = {}

    for dims in STANDARD_SPATIAL_DIMS:
        if dims[0] in reference.dims and dims[1] in reference.dims:
            coord_dict = {
                dims[0]: reference[dims[0]],
                dims[1]: reference[dims[1]],
            }
    if not coord_dict:  # pragma: no cover
        raise ValueError(
            "No standard spatial dimensions (y, x) or (latitude, longitude) found in reference. "
            f"Something is wrong with your reference dimensions: ({reference.dims})."
        )

    collocated_xds = collocated_xds.assign_coords(coord_dict)

    # Set back attributes and encoding
    collocated_xds.rio.update_attrs(other.attrs, inplace=True)
    collocated_xds.rio.update_encoding(other.encoding, inplace=True)

    return collocated_xds


# Is not lazy yet in GeoUtils
@dask.guard_compute(max_computes=1)
@any_raster_to_xr_ds
def sieve(
    xds: xr.DataArray, sieve_thresh: int, connectivity: int = 4
) -> AnyXrDataStructure:
    """
    Sieve a classified raster, removing small objects smaller than the given threshold.

    Warning:
        Non-integer rasters are cast to :code:`np.uint8` before sieving, so be sure that
        your data is classified.

    Warning:
        With dask usage, this function is not lazy (yet)!

    Args:
        xds (:any:`AnyRasterType`): Path to the raster or a rasterio dataset or a xarray
        sieve_thresh (int): Sieving threshold in pixels
        connectivity (int): Connectivity, either 4 or 8

    Returns:
        AnyXrDataStructure: Sieved xarray

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> classified_path = AnyPath(tmp_dir.name) / "classified.tif"
        >>> with rasterio.open(
        ...     str(classified_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 9], [1, 1, 1], [1, 1, 1]], dtype="uint8"), 1)
        >>>
        >>> # The lone class-9 pixel is smaller than the threshold: removed
        >>> sieved_xds = sieve(classified_path, sieve_thresh=2)
        >>> np.unique(sieved_xds.data).tolist()
        [1]
    """
    if dask.is_chunked(xds):
        LOGGER.warning("'sieve' function is not lazy yet. Computing the raster.")
        xds = xds.compute()

    # A Dataset has no .dtype: check the dtype of every variable
    if isinstance(xds, xr.Dataset):
        needs_cast = any(dtype.kind not in "biu" for dtype in xds.dtypes.values())
    else:
        needs_cast = xds.dtype.kind not in "biu"
    if needs_cast:
        LOGGER.warning(
            "Sieving takes classified rasters. Converting the raster to uint8."
        )
        # Preserve attributes and encodings: Dataset.astype drops the
        # variables' encoding, so cast variable by variable
        if isinstance(xds, xr.Dataset):
            xds = xds.copy(
                data={
                    name: var.copy(data=var.astype("uint8"))
                    for name, var in xds.data_vars.items()
                }
            )
        else:
            xds = xds.copy(data=xds.astype("uint8"))

    return xds.rst.sieve(size=sieve_thresh, connectivity=connectivity)


def get_dim_img_path(
    dim_path: AnyPathStrType, img_name: str = "*", get_list: bool = False
) -> list[AnyPathType] | AnyPathStrType:
    """
    Get the image path (:code:`.img`) from a :code:`BEAM-DIMAP` data.

    A :code:`BEAM-DIMAP` file cannot be opened by rasterio, although its :code:`.img` file can.

    Args:
        dim_path (:any:`AnyPathStrType`): DIM path (.dim or .data)
        img_name (str): .img file name (or regex), in case there are multiple .img files (i.e. for S3 data)
        get_list (bool): If True, return the list of all matching .img files

    Returns:
        list[AnyPathType] | AnyPathStrType: .img file (or list of .img files if :code:`get_list` is True)

    Example:
        >>> import os
        >>> import tempfile
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> dim_path = AnyPath(tmp_dir.name) / "product.dim"  # BEAM-DIMAP image
        >>> data_dir = AnyPath(tmp_dir.name) / "product.data"
        >>> os.mkdir(str(data_dir))
        >>> with open(str(dim_path), "w") as file:
        ...     _ = file.write("dummy")
        >>> with open(str(data_dir / "band_1.img"), "w") as file:
        ...     _ = file.write("dummy")
        >>> img_path = get_dim_img_path(dim_path)
        >>> img_path.name
        'band_1.img'
    """
    dim_path = AnyPath(dim_path)
    if dim_path.suffix == ".dim":
        dim_path = dim_path.with_suffix(".data")

    assert dim_path.suffix == ".data" and dim_path.is_dir()

    return path.get_file_in_dir(
        dim_path, img_name, extension="img", exact_name=True, get_list=get_list
    )


# Is lazy
@dask.guard_compute(max_computes=0)
@any_raster_to_xr_ds
def get_extent(xds: AnyXrDataStructure) -> gpd.GeoDataFrame:
    """
    Get the extent of a raster as a :code:`geopandas.GeoDataFrame`.

    Args:
        xds (:any:`AnyRasterType`): Path to the raster or a rasterio dataset or a xarray

    Returns:
        :class:`geopandas:geopandas.GeoDataFrame`: Extent as a :code:`geopandas.GeoDataFrame`

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.ones((3, 3), dtype="uint8"), 1)
        >>> extent1 = get_extent(raster_path)
        >>> extent1.crs.to_epsg()
        4326
        >>>
        >>> # or
        >>> with rasterio.open(str(raster_path)) as ds:
        ...     extent2 = get_extent(ds)
        >>>
        >>> # Assert those two approaches give the same result
        >>> extent1.equals(extent2)
        True
    """
    return vectors.get_geodf(geom=[*xds.rst.bounds], crs=xds.rst.crs)


@any_raster_to_xr_ds
def get_footprint(xds: AnyXrDataStructure) -> gpd.GeoDataFrame:
    """
    Get the real footprint of the product, excluding the nodata pixels
    (i.e. the valid extent, *emprise utile* in French)

    Warning:
        With dask usage, this function is not lazy (yet) (it depends on :func:`vectorize`).

    Args:
        xds (:any:`AnyRasterType`): Path to the raster or a rasterio dataset or a xarray
    Returns:
        :class:`geopandas:geopandas.GeoDataFrame`: Footprint as a GeoDataFrame

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326", nodata=0,
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.array([[1, 1, 2], [1, 2, 2], [0, 2, 2]], dtype="uint8"), 1)
        >>> footprint1 = get_footprint(raster_path)
        >>>
        >>> # or
        >>> with rasterio.open(str(raster_path)) as ds:
        ...     footprint2 = get_footprint(ds)
        >>>
        >>> # Assert those two approaches give the same result
        >>> footprint1.equals(footprint2)
        True
    """
    footprint = get_valid_vector(xds)
    return geometry.get_wider_exterior(footprint)


# Is lazy
@dask.guard_compute(max_computes=0)
def merge_vrt(
    paths: list[AnyPathStrType] | None = None,
    merged_path: AnyPathStrType | None = None,
    abs_path: bool = False,
    **kwargs,
) -> None:
    """
    Merge rasters as a VRT. Uses :code:`gdalbuildvrt`.

    See: https://gdal.org/programs/gdalbuildvrt.html

    This function handles rasters with different projections by creating
    intermediate VRTs used for warping (longer to open).

    Args:
        paths (list[AnyPathStrType]): Paths of the rasters to be merged, with the same CRS.
            Deprecated alias: :code:`crs_paths`
        merged_path (:any:`AnyPathStrType`): Path to the merged raster. Deprecated alias: :code:`crs_merged_path`
        abs_path (bool): If True, the VRT uses absolute paths; otherwise, relative paths (default)
        **kwargs: Other :code:`gdalbuildvrt` arguments (dashed CLI options, i.e. :code:`{"-srcnodata": "255"}`)

    Example:
        >>> paths_utm32630 = ["path/to/raster1.tif", "path/to/raster2.tif", "path/to/raster3.tif"]
        >>> paths_utm32631 = ["path/to/raster4.tif", "path/to/raster5.tif"]
        >>>
        >>> mosaic_32630 = "path/to/mosaic_32630.vrt"
        >>> mosaic_32631 = "path/to/mosaic_32631.vrt"
        >>>
        >>> # Create mosaic, one per CRS (longer to open, needs gdalbuildvrt in PATH)
        >>> merge_vrt(paths_utm32630, mosaic_32630)  # doctest: +SKIP
        >>> merge_vrt(paths_utm32631, mosaic_32631, **{"-srcnodata": "255", "-vrtnodata": "0"})  # doctest: +SKIP
    """
    if "crs_paths" in kwargs:
        paths = kwargs.pop("crs_paths")
        logs.deprecation_warning(
            "'crs_paths' is deprecated in merge_vrt. Replace it by 'paths'."
        )
    if "crs_merged_path" in kwargs:
        merged_path = kwargs.pop("crs_merged_path")
        logs.deprecation_warning(
            "'crs_merged_path' is deprecated in merge_vrt. Replace it by 'merged_path'."
        )
    if paths is None or merged_path is None:
        raise TypeError(
            "merge_vrt() missing required arguments: 'paths' and/or 'merged_path'"
        )

    import rasterio
    from rasterio import shutil as rio_shutil
    from rasterio.vrt import WarpedVRT

    # Copy paths in order not to modify it in place (replacing str by Paths for example)
    paths_cp = paths.copy()

    # Manage cloud paths (gdalbuildvrt needs url or true filepaths)
    merged_path = AnyPath(merged_path)

    # 'crs' is an internal option (used for the intermediate warping), not a CLI option
    first_crs = kwargs.pop("crs", None)
    for i, curr_path in enumerate(paths_cp):
        curr_path = AnyPath(curr_path)

        # Download file if VRT is needed
        if path.is_cloud_path(curr_path):
            curr_path = s3.download(curr_path, merged_path.parent / curr_path.name)

        with rasterio.open(str(curr_path), mode="r") as src:
            if first_crs is None:
                first_crs = src.crs
            else:
                # Reproject bands if needed
                if first_crs != src.crs:
                    crs_epsg = first_crs.to_epsg()
                    with WarpedVRT(src, **{"crs": first_crs.to_epsg()}) as vrt:
                        # At this point 'vrt' is a full dataset with dimensions,
                        # CRS, and spatial extent matching 'vrt_options'.
                        new_name = path.get_filename(curr_path) + f"_{crs_epsg}.vrt"
                        new_path = os.path.join(str(merged_path.parent), new_name)
                        rio_shutil.copy(vrt, new_path, driver="vrt")

                        try:
                            # Set to relative
                            # This is clearly a hack, but GDAL doesn't handle any copy with relative path
                            # See https://github.com/rasterio/rasterio/discussions/2720
                            vrt_root = xml.read(new_path)
                            xml.update_attrib(
                                vrt_root, "SourceDataset", "relativeToVRT", "1"
                            )
                            xml.update_txt(
                                vrt_root,
                                "SourceDataset",
                                curr_path.relative_to(merged_path.parent),  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]
                            )
                            xml.write(vrt_root, new_path)
                        except ValueError as ex:  # pragma: no cover
                            LOGGER.warning(f"Your VRT will be absolute as {str(ex)}")

                        # Add in place
                        curr_path = new_path

        paths_cp[i] = curr_path

    # Create relative paths
    vrt_root = os.path.dirname(str(merged_path))
    try:
        if abs_path:
            paths = [strings.to_cmd_string(path.to_abspath(p)) for p in paths_cp]
            merged_path = strings.to_cmd_string(merged_path.resolve())
        else:
            paths = [
                strings.to_cmd_string(path.real_rel_path(p, vrt_root)) for p in paths_cp
            ]
            merged_path = strings.to_cmd_string(
                path.real_rel_path(merged_path, vrt_root)
            )

    except ValueError:  # pragma: no cover
        # ValueError when merged_path and paths are not on the same disk
        paths = [strings.to_cmd_string(str(p)) for p in paths_cp]
        merged_path = strings.to_cmd_string(str(merged_path))

    # Run cmd
    gdal_build_vrt_exe = os_utils.gdalbuildvrt_exe()

    # CLI options are the ones starting with a dash; the others are warned and dropped
    for k in [k for k in kwargs if not k.startswith("-")]:
        LOGGER.warning(f"'{k}' is not a gdalbuildvrt option and will be ignored.")
        del kwargs[k]

    arg_list = [val for item in kwargs.items() for val in item]
    try:
        vrt_cmd = [gdal_build_vrt_exe, merged_path, *paths, *arg_list]
        misc.run_cli(vrt_cmd, cwd=vrt_root)

    except RuntimeError:  # pragma: no cover
        # Manage too long command line
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = os.path.join(tmp_dir, "list.txt")
            with open(tmp_file, "w+") as f:
                for p in paths:
                    p = str(p).replace('"', "")
                    f.write(f"{p}\n")

            vrt_cmd = [
                gdal_build_vrt_exe,
                "-input_file_list",
                tmp_file,
                merged_path,
                *arg_list,
            ]

            misc.run_cli(vrt_cmd, cwd=vrt_root)


# Is lazy
@dask.guard_compute(max_computes=0)
@misc.strip_kwargs
def merge_gtiff(
    rasters_paths: list[AnyPathStrType], merged_path: AnyPathStrType, **kwargs
) -> None:
    """
    Merge a list of rasters into a single GeoTiff.

    The rasters are merged with geoutils' :code:`merge_rasters` using its default arguments,
    so you can pass the relevant arguments through :code:`kwargs`.
    For example, to modify the merging method, you can pass :code:`merge_algorithm="max"`.

    Args:
        rasters_paths (list[AnyPathStrType]): Paths of the rasters to be merged
        merged_path (:any:`AnyPathStrType`): Path to the merged raster
        **kwargs: Other :code:`geoutils.merge_rasters` arguments
            (i.e. :code:`reference`, :code:`merge_algorithm`, :code:`resampling_method`, :code:`use_ref_bounds`).
            Arguments :code:`merge_rasters` doesn't accept are warned and dropped.

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> first_path = AnyPath(tmp_dir.name) / "first.tif"
        >>> second_path = AnyPath(tmp_dir.name) / "second.tif"
        >>> with rasterio.open(
        ...     str(first_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.full((3, 3), 1, dtype="uint8"), 1)
        >>> with rasterio.open(
        ...     str(second_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(3, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.full((3, 3), 2, dtype="uint8"), 1)
        >>>
        >>> # Merge the two adjacent rasters into a single one
        >>> merged_path = AnyPath(tmp_dir.name) / "merged.tif"
        >>> merge_gtiff([first_path, second_path], merged_path)
        >>> with rasterio.open(str(merged_path)) as merged:
        ...     merged.width, merged.height, merged.dtypes
        (6, 3, ('uint8',))
    """
    try:
        rasters_to_merge = [
            gu.Raster(raster_path) if path.is_path(raster_path) else raster_path
            for raster_path in rasters_paths
        ]
        # Arguments merge_rasters doesn't accept are handled by 'strip_kwargs'
        merged_raster = gu.raster.merge_rasters(
            rasters=rasters_to_merge,  # ty: ignore[invalid-argument-type] (gu.merge_rasters also accepts paths)
            **kwargs,
        ).to_xarray("Merged")
        if merged_path:
            dtype = kwargs.pop("dtype", rasters_to_merge[0].dtype)  # type: ignore[union-attr,assignment] # ty: ignore[missing-union-attribute] (raster paths are converted to gu.Raster above)
            from rasterio.errors import RasterBlockError

            try:
                write(merged_raster, merged_path, dtype=dtype, **kwargs)
            except RasterBlockError as ex:
                LOGGER.warning(f"Error with blocks! {ex}")
                write(merged_raster, merged_path, dtype=dtype, blocksize=512, **kwargs)
    except Exception:
        from sertit import rasters_rio

        return rasters_rio.merge_gtiff(rasters_paths, merged_path, **kwargs)


def unpackbits(array: np.ndarray, nof_bits: int) -> np.ndarray:
    """
    Unpack an array into its bits, using a function found
    `here <https://stackoverflow.com/questions/18296035/how-to-extract-the-bits-of-larger-numeric-numpy-data-types>`_

    Args:
        array (np.ndarray): Array to unpack
        nof_bits (int): Number of bits to unpack

    Returns:
        :class:`numpy:numpy.ndarray`: Unpacked array

    Example:
        >>> import numpy as np
        >>> bit_array = np.array([[1, 1, 3], [4, 2, 0], [4, 3, 2]], dtype="uint8")
        >>>
        >>> # Unpack 8 bits (8*1, as itemsize of uint8 is 1)
        >>> unpacked = unpackbits(bit_array, 8)
        >>> unpacked.shape
        (3, 3, 8)
        >>> unpacked[0, 0].tolist()
        [1, 0, 0, 0, 0, 0, 0, 0]
        >>> unpacked[0, 2].tolist()
        [1, 1, 0, 0, 0, 0, 0, 0]
    """
    xshape = list(array.shape)
    array = array.reshape([-1, 1])
    msk = 2 ** np.arange(nof_bits, dtype=array.dtype).reshape([1, nof_bits])
    uint8_packed = (array & msk).astype(bool).astype(np.uint8)
    try:
        unpacked = uint8_packed.reshape(xshape + [nof_bits])
    except IndexError:  # pragma: no cover
        # Workaround for weird bug in reshape with dask
        unpacked = uint8_packed.compute().reshape(xshape + [nof_bits])

    return unpacked


# Is lazy
@dask.guard_compute(max_computes=0)
def read_bit_array(
    bit_mask: xr.DataArray | np.ndarray | da_array, bit_id: int | list[int]
) -> np.ndarray | list[np.ndarray]:
    """
    Read bit arrays as a succession of binary masks
    (i.e. read a slice of the bit mask, slice number :code:`bit_id`)

    Args:
        bit_mask (xr.DataArray | np.ndarray): Bit array to read
        bit_id (int | list[int]): Bit ID of the slice to be read
          Example: read the bit 0 of the mask as a cloud mask (Theia)

    Returns:
        np.ndarray | list[np.ndarray]: Binary mask or list of binary masks if a list of bit_id is given

    Example:
        >>> import numpy as np
        >>> bit_array = np.array([[1, 1, 3], [4, 2, 0], [4, 3, 2]], dtype="uint8")
        >>>
        >>> # Get the 2nd bit array
        >>> read_bit_array(bit_array, 2)
        array([[0, 0, 0],
               [1, 0, 0],
               [1, 0, 0]], dtype=uint8)
    """
    if isinstance(bit_mask, np.ndarray):
        bit_mask = np.nan_to_num(bit_mask)
    elif isinstance(bit_mask, xr.DataArray):
        orig_dtype = bit_mask.encoding.get("dtype")
        bit_mask = bit_mask.fillna(0).data
        if orig_dtype is not None and bit_mask.dtype != orig_dtype:
            bit_mask = bit_mask.astype(orig_dtype)
    else:
        # dask array
        bit_mask = np.nan_to_num(bit_mask)

    # Get the number of bits
    nof_bits = 8 * bit_mask.dtype.itemsize

    # Read cloud mask as bits
    msk = unpackbits(bit_mask, nof_bits)

    # Only keep the bit number bit_id and reshape the vector
    bit_arr: np.ndarray | list[np.ndarray]
    if isinstance(bit_id, list):
        bit_arr = [msk[..., bid] for bid in bit_id]
    else:
        bit_arr = msk[..., bit_id]

    return bit_arr


# Is lazy
@dask.guard_compute(max_computes=0)
def read_uint8_array(
    bit_mask: xr.DataArray | np.ndarray | da_array, bit_id: int | list[int]
) -> np.ndarray | list[np.ndarray]:
    """
    Read 8 bit arrays as a succession of binary masks.

    Forces array to :code:`np.uint8`.

    See :py:func:`read_bit_array`.

    Args:
        bit_mask (xr.DataArray | np.ndarray): Bit array to read
        bit_id (int | list[int]): Bit ID of the slice to be read
          Example: read the bit 0 of the mask as a cloud mask (Theia)

    Returns:
        np.ndarray | list[np.ndarray]: Binary mask or list of binary masks if a list of bit_id is given

    Example:
        >>> import numpy as np
        >>> bit_array = np.array([[1, 1, 3], [4, 2, 0], [4, 3, 2]], dtype="int16")
        >>>
        >>> # Read the 0th bit (the array is cast to uint8 beforehand)
        >>> read_uint8_array(bit_array, 0).tolist()
        [[1, 1, 1], [0, 0, 0], [0, 1, 0]]
    """
    if isinstance(bit_mask, np.ndarray):
        bit_mask = np.nan_to_num(bit_mask)
    elif isinstance(bit_mask, xr.DataArray):
        bit_mask = bit_mask.fillna(0).data
    else:
        # dask array
        bit_mask = np.nan_to_num(bit_mask)

    return read_bit_array(bit_mask.astype(np.uint8), bit_id)


# Is lazy
@utils.requires(("rioxarray", "geo"))
@dask.guard_compute(max_computes=0)
def set_metadata(
    naked_xda: xr.DataArray, mtd_xda: xr.DataArray, new_name: str | None = None
) -> xr.DataArray:
    """
    Set metadata from a :code:`xr.DataArray` to another (including CRS, nodata and encoding).

    Useful when performing operations on xarray that result in metadata loss such as sums.

    Args:
        naked_xda (xr.DataArray): :class:`xarray:xarray.DataArray` to complete
        mtd_xda (xr.DataArray): DataArray with the correct metadata
        new_name (str): New name for naked DataArray

    Returns:
        xr.DataArray: Complete DataArray

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> mtd = xr.DataArray(
        ...     np.zeros((3, 3), dtype="uint8"), dims=("y", "x"), name="dem"
        ... )
        >>> mtd.attrs["units"] = "m"
        >>> mtd = mtd.rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=True)
        >>> mtd = mtd.rio.write_crs("EPSG:4326", inplace=True)
        >>>
        >>> # A sum loses the metadata
        >>> doubled = mtd + mtd
        >>>
        >>> # Set the metadata back (and optionally a new name)
        >>> fixed = set_metadata(doubled, mtd, new_name="double")
        >>> fixed.name
        'double'
        >>> fixed.attrs["units"]
        'm'
        >>> fixed.rio.crs.to_epsg()
        4326
    """
    from rioxarray.exceptions import MissingCRS

    with contextlib.suppress(MissingCRS):
        naked_xda.rst.set_crs(mtd_xda.rst.crs)

    if new_name:
        naked_xda = naked_xda.rename(new_name)
        naked_xda.attrs["long_name"] = new_name

    naked_xda.rio.update_attrs(mtd_xda.attrs, inplace=True)
    naked_xda.rio.update_encoding(mtd_xda.encoding, inplace=True)
    naked_xda.rst.nodata = mtd_xda.rst.nodata

    return naked_xda


# Is lazy
@utils.requires(("rioxarray", "geo"))
@dask.guard_compute(max_computes=0)
def set_nodata(xda: xr.DataArray, nodata_val: float) -> xr.DataArray:
    """
    Set the nodata value of an xarray that has no default nodata value.

    In the data array, the no-data pixels are set to :code:`np.nan`.
    The encoded value is kept in the geoutils metadata.

    Args:
        xda (xr.DataArray): :class:`xarray:xarray.DataArray`
        nodata_val (float): Nodata value

    Returns:
        xr.DataArray: DataArray with nodata set

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> A = xr.DataArray(dims=("x", "y"), data=np.zeros((3, 3), dtype=np.uint8))
        >>> A[0, 0] = 1
        >>>
        >>> # The nodata pixels become NaN, the value is kept in the metadata
        >>> A_nodata = set_nodata(A, 0)
        >>> A_nodata.dtype
        dtype('float32')
        >>> float(A_nodata.attrs["_FillValue"])
        0.0
        >>> A_nodata.data.tolist()[0]
        [1.0, nan, nan]
    """
    # Where removes encoding so save them and set them back in place
    encoding = xda.encoding

    # Set nodata in the array
    xda = xda.where(xda.data != nodata_val)

    # Set encoding back
    xda.rio.update_encoding(encoding, inplace=True)

    # Set nodata in the attributes and encoding
    xda.rst.set_nodata(nodata_val)
    return xda


# Is lazy
@dask.guard_compute(max_computes=0)
def where(
    cond, if_true, if_false, master_xda: xr.DataArray | None = None, new_name: str = ""
) -> xr.DataArray:
    """
    Overloads :code:`xr.where` with:

    - setting metadata of :code:`master_xda`
    - preserving the nodata pixels of the :code:`master_xda`

    If :code:`master_xda` is None, use it like :code:`xr.where`.
    Else, it outputs a :code:`xarray.DataArray` with the same dtype as :code:`master_xda`.

    Warning:
        If you don't give a :code:`master_xda`,
        it is better to pass numpy arrays to :code:`if_false` and :code:`if_true` keywords
        as passing xarrays interferes with the output metadata (you may lose the CRS and so on).
        Just pass :code:`if_true=true_xda.data` in place of :code:`if_true=true_xda` and the same for :code:`if_false`

    Args:
        cond (scalar, array, Variable, DataArray or Dataset): Conditional array
        if_true (scalar, array, Variable, DataArray or Dataset): What to do if :code:`cond` is True
        if_false (scalar, array, Variable, DataArray or Dataset):  What to do if :code:`cond` is False
        master_xda: Master :code:`xr.DataArray` used to set the metadata and the nodata
        new_name (str): New name of the array

    Returns:
        :class:`xarray:xarray.DataArray`: Where array with correct mtd and nodata pixels

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> A = xr.DataArray(dims=("x", "y"), data=[[1, 0, 5], [np.nan, 0, 0]])
        >>> mask_A = where(A > 3, 0, 1, A, new_name="mask_A")
        >>> mask_A.name
        'mask_A'
        >>> # The nodata pixel of A is preserved as NaN
        >>> mask_A.data.tolist()
        [[1.0, 1.0, 0.0], [nan, 1.0, 1.0]]
    """
    # Enforce condition
    where_xda = xr.where(cond, if_true, if_false)

    if master_xda is not None:
        # Convert to master dtype
        if where_xda.dtype != master_xda.dtype:
            where_xda = where_xda.astype(master_xda.dtype)

        # Convert to datarray if needed
        if not isinstance(where_xda, xr.DataArray):
            where_xda = master_xda.copy(data=where_xda)

        # Set nodata to nan
        where_xda = where_xda.where(~np.isnan(master_xda))

        # Set mtd
        where_xda = set_metadata(where_xda, master_xda, new_name=new_name)

    return where_xda


# Is lazy
@utils.requires(("xdem", "geo"))
@dask.guard_compute(max_computes=0)
@any_raster_to_xr_ds
@misc.strip_kwargs
def hillshade(
    xds: xr.DataArray, azimuth: float = 315, altitude: float = 45, **kwargs
) -> AnyXrDataStructure:
    """
    Compute the hillshade of a DEM from an azimuth and an altitude angle (in degrees).

    Aims to replace the `gdaldem CLI <https://gdal.org/programs/gdaldem.html>`_

    Args:
        xds (:any:`AnyRasterType`): Path to the DEM, its dataset, its :code:`xarray` or a tuple containing its array and metadata
        azimuth (float): Azimuth of the light, in degrees. 0 if it comes from the top of the raster, 90 from the east, ...
        altitude (float): Altitude angle of the light, in degrees (90 is directly overhead).
            The deprecated :code:`zenith` keyword can still be used, in which case :code:`altitude = 90 - zenith`.
        **kwargs: Other :code:`xdem.dem.hillshade` arguments
            Arguments it doesn't accept are warned and dropped

    Returns:
        AnyXrDataStructure: Hillshade

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> dem_path = AnyPath(tmp_dir.name) / "dem.tif"
        >>> with rasterio.open(
        ...     str(dem_path), "w", driver="GTiff", dtype="float32",
        ...     width=5, height=5, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 5, 1, 1),
        ... ) as out:
        ...     out.write((np.arange(25) * 10).reshape(5, 5).astype("float32"), 1)
        >>>
        >>> hillshade_rst = hillshade(dem_path)
        >>> hillshade_rst.name
        'hillshade'
        >>> hillshade_rst.rst.shape
        (5, 5)
        >>> # Valid pixels are strictly positive (edges are NaN)
        >>> float(np.nanmax(hillshade_rst.data.compute())) > 0
        True
    """
    if "zenith" in kwargs:
        logs.deprecation_warning(
            "'zenith' is deprecated. Use 'altitude' instead (altitude = 90-zenith)."
        )
        altitude = 90 - kwargs.pop("zenith")

    # 'name' is an internal option, not an xdem one
    name = kwargs.pop("name", "hillshade")

    import xdem  # noqa

    # Arguments xdem doesn't accept are handled by 'strip_kwargs'
    hillshade = xds.dem.hillshade(azimuth=azimuth, altitude=altitude, **kwargs)

    hillshade = hillshade.rename(name)
    hillshade.attrs["long_name"] = "hillshade"

    return hillshade


# Is lazy
@utils.requires(("xdem", "geo"))
@dask.guard_compute(max_computes=0)
@any_raster_to_xr_ds
@misc.strip_kwargs
def slope(
    xds: xr.DataArray, in_pct: bool = False, in_rad: bool = False, **kwargs
) -> AnyXrDataStructure:
    """
    Compute the slope of a DEM (in degrees).

    Aims to replace the `gdaldem CLI <https://gdal.org/programs/gdaldem.html>`_

    Args:
        xds (:any:`AnyRasterType`): Path to the DEM, its dataset, its :code:`xarray` or a tuple containing its array and metadata
        in_pct (bool): Outputs slope in percents
        in_rad (bool): Outputs slope in radians. Not taken into account if :code:`in_pct == True`
        **kwargs: Other :code:`xdem.dem.slope` arguments
            Arguments it doesn't accept are warned and dropped

    Returns:
        AnyXrDataStructure: Slope

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> dem_path = AnyPath(tmp_dir.name) / "dem.tif"
        >>> with rasterio.open(
        ...     str(dem_path), "w", driver="GTiff", dtype="float32",
        ...     width=5, height=5, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 5, 1, 1),
        ... ) as out:
        ...     out.write((np.arange(25) * 10).reshape(5, 5).astype("float32"), 1)
        >>>
        >>> slope_rst = slope(dem_path)
        >>> slope_rst.name
        'slope'
        >>> slope_rst.rst.shape
        (5, 5)
        >>> # Valid pixels are strictly positive (edges are NaN)
        >>> float(np.nanmax(slope_rst.data.compute())) > 0
        True
    """
    # 'name' is an internal option, not an xdem one
    name = kwargs.pop("name", "slope")

    import xdem  # noqa

    # Arguments xdem doesn't accept are handled by 'strip_kwargs'
    slope = xds.dem.slope(degrees=not in_rad, **kwargs)

    if in_pct:
        if not in_rad:
            slope *= DEG_2_RAD
        slope = 100 * np.tan(slope)

    slope = slope.rename(name)
    slope.attrs["long_name"] = "slope"

    return slope


# Is lazy
@utils.requires(("xdem", "geo"))
@dask.guard_compute(max_computes=0)
@any_raster_to_xr_ds
@misc.strip_kwargs
def aspect(xds: xr.DataArray, **kwargs) -> AnyXrDataStructure:
    """
    Compute the aspect of a DEM.

    Args:
        xds (:any:`AnyRasterType`): Path to the DEM, its dataset, its :code:`xarray` or a tuple containing its array and metadata
        **kwargs: Other :code:`xdem.dem.aspect` arguments
            Arguments it doesn't accept are warned and dropped

    Returns:
        AnyXrDataStructure: Aspect

    Example:
        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> from sertit import AnyPath
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> dem_path = AnyPath(tmp_dir.name) / "dem.tif"
        >>> with rasterio.open(
        ...     str(dem_path), "w", driver="GTiff", dtype="float32",
        ...     width=5, height=5, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 5, 1, 1),
        ... ) as out:
        ...     out.write((np.arange(25) * 10).reshape(5, 5).astype("float32"), 1)
        >>>
        >>> aspect_rst = aspect(dem_path)
        >>> aspect_rst.name
        'aspect'
        >>> aspect_rst.rst.shape
        (5, 5)
        >>> # Valid pixels are within [0, 360] (edges are NaN)
        >>> float(np.nanmax(aspect_rst.data.compute())) <= 360
        True
    """
    # 'name' is an internal option, not an xdem one
    name = kwargs.pop("name", "aspect")

    import xdem  # noqa

    # Arguments xdem doesn't accept are handled by 'strip_kwargs'
    aspect = xds.dem.aspect(**kwargs)

    aspect = aspect.rename(name)
    aspect.attrs["long_name"] = "aspect"

    return aspect


# TODO: add other DEM-related functions like 'curvature', etc if needed. Create a dedicated module?


def from_deg_to_meters(
    deg: float,
    lat: float | None = None,
    decimals: int = 2,
    average_lat_lon: bool = False,
) -> float:
    """
    Approximately convert a distance in degrees to a distance in meters.

    Only true at the Equator if lat is not given.
    Very inaccurate for longitude distances elsewhere.
    If lat is given, the longitude distance is corrected for the latitude.

    See https://wiki.openstreetmap.org/wiki/Precision_of_coordinates

    Args:
        deg (float): Distance in degrees
        lat (float): Latitude (useful if the distance is longitudinal)
        decimals (int): To round the distance, as the precision can be poor here
        average_lat_lon (bool): Average between lat distance and lon distance

    Returns:
        float: Distance in meters

    Example:
        >>> # 1 degree of latitude, at the Equator
        >>> print(from_deg_to_meters(1))
        111120.0
        >>> # Longitudinal distance at lat 48.6: corrected for the latitude
        >>> print(from_deg_to_meters(1, lat=48.6))
        73484.97
        >>> # Or averaged between lat and lon distances
        >>> print(from_deg_to_meters(1, lat=48.6, average_lat_lon=True))
        92302.49
    """
    dist = float(deg) * DEG_LAT_TO_M

    if lat is not None:
        dist_lon = abs(dist * np.cos(lat * DEG_2_RAD))
        dist = (dist + dist_lon) / 2 if average_lat_lon else dist_lon

    return np.round(dist, decimals)


def from_meters_to_deg(
    meters: float,
    lat: float | None = None,
    decimals: int = 7,
    average_lat_lon: bool = False,
) -> float:
    """
    Approximately convert a distance in meters to a distance in degrees.
    Only true at the Equator if lat is not given.
    Very inaccurate for longitude distances elsewhere.

    See https://wiki.openstreetmap.org/wiki/Precision_of_coordinates

    Args:
        meters (float): Distance in meters
        lat (float): Latitude (useful if the distance is longitudinal)
        decimals (int): To round the distance, as the precision can be poor here. 7 decimals is equivalent to a centimetric precision
        average_lat_lon (bool): Average between lat distance and lon distance

    Returns:
        float: Distance in degrees

    Example:
        >>> # 111120 meters at the Equator: 1 degree
        >>> print(from_meters_to_deg(111120))
        1.0
        >>> # Longitudinal distance at lat 48.6: corrected for the latitude
        >>> print(from_meters_to_deg(10000, lat=48.6))
        0.1360822
    """
    dist = float(meters) / DEG_LAT_TO_M

    if lat is not None:
        dist_lon = abs(dist / np.cos(lat * DEG_2_RAD))
        dist = (dist + dist_lon) / 2 if average_lat_lon else dist_lon

    return np.round(dist, decimals)


# Is lazy
@dask.guard_compute(max_computes=0)
def classify(
    raster: xr.DataArray,
    bins: list[float],
    values: Any,
    right: bool = False,
    new_name: str | None = None,
) -> xr.DataArray:
    """
    Classify a raster according to the given bin edges and its corresponding values.

    Example of usecase: classifying a fire severity.

    Args:
        raster (xr.DataArray): Raster to classify
        bins (list[float]): Bin edges. Should be monotonic.
        values (list): Values to set for each bin. There should be one more value than the number of bins.
        right (bool): Indicating whether the intervals include the right or the left bin edge. Default behavior is (right==False) indicating that the interval does not include the right edge. The left bin end is open in this case, i.e., bins[i-1] <= x < bins[i] is the default behavior for monotonically increasing bins.
        new_name (str): New name to be set

    Returns:
        :class:`xarray:xarray.DataArray`: Classified raster

    Examples:
        >>> import numpy as np
        >>> import xarray as xr
        >>> dnbr = xr.DataArray(np.array([0.1, 0.5, 0.9]), dims=("y",))
        >>> fire_severity = classify(dnbr, [0.27, 0.66], [2, 3, 4])
        >>> fire_severity.data.tolist()
        [2.0, 3.0, 4.0]
    """
    assert len(values) == len(bins) + 1, (
        "The number of values should equal the number of bins plus one."
    )

    assert None not in bins, f"'None' cannot be a bin: {bins}"

    if dask.is_chunked(raster):
        import dask.array as da

        # Get the classes values
        if not isinstance(raster, da.Array):
            values = da.from_array(values, chunks="auto")

        # Get the digitized indexes according to input bins
        arr = values.vindex[
            xr.apply_ufunc(np.digitize, raster, bins, right, dask="allowed").data
        ]
    else:
        # Get the classes values
        if not isinstance(values, np.ndarray):
            values = np.array(values)

        # Get the digitized indexes according to input bins
        arr = values[xr.apply_ufunc(np.digitize, raster, bins, right)]

    # Create DataArray and set nodata
    classified_raster = raster.copy(data=arr).where(~np.isnan(raster))

    # Assign new name (if existing)
    if new_name is not None:
        classified_raster = classified_raster.rename(new_name)
        classified_raster.attrs["long_name"] = new_name
    return classified_raster


# Is lazy (even if DEM is cached?)
@utils.requires(("xdem", "geo"))
@dask.guard_compute(max_computes=0)
@any_raster_to_xr_ds
def reproject(
    src_xda: xr.DataArray,
    pixel_size: float | None = None,
    shape: tuple[int, int] | None = None,
    resampling: Resampling = Resampling.bilinear,
    dst_crs: CRS | None = None,
    # dst_transform: Affine = None,
    # gcps: control.GroundControlPoint = None,
    nodata: float | None = None,
    num_threads: int | None = None,
    name: str | None = None,
    # under this, arguments only for reprojecting with RPCs
    # rpcs: rpc.RPC = None,
    dem_path: AnyPathStrType | None = None,
    extent: gpd.GeoDataFrame | None = None,
    vcrs: str | int | None = None,
    caching_folder: AnyPathStrType | None = None,
    **kwargs,
) -> xr.DataArray:
    """
    Function handling all cases of reprojection, with and without RPCs, for both plain and
    chunked (dask) arrays.

    Wraps geoutils' :code:`reproject` (:code:`xr.rst.reproject`) so that any
    :code:`AnyRasterType` can be reprojected and the result returned as a :code:`xarray`.

    Warning:
        RPC management is much more complex and necessitates more arguments.

        Cloud-stored DEM cannot be used as is. They will be cached and then used.
        Performance can be affected.

        Orthorectifying data with RPC uses a DEM. This DEM should have its height based on
        the ellipsoid. If your DEM doesn't have a vertical CRS set, please provide it with
        :code:`vcrs`.

        Note that in some cases, the vertical CRS is set by default.
        This library recognizes files with :code:`Copernicus` or :code:`COPDEM` in their name
        (based on :code:`EGM08`). :code:`xdem` may recognize other files. See
        `the documentation <https://xdem.readthedocs.io/en/stable/vertical_ref.html>`_ for
        more insights.

    Args:
        src_xda (:any:`AnyRasterType`): Raster to be reprojected
        pixel_size (float): Destination pixel size (in the destination CRS units). If not provided, the pixel size will be deduced from other parameters.
        shape (tuple[int, int]): Destination shape (height, width). If not provided, the shape will be deduced from other parameters. Supersedes :code:`pixel_size`.
        resampling (Resampling): :class:`rasterio:rasterio.enums.Resampling` method. Defaults to :code:`Resampling.bilinear`.
        dst_crs (CRS): Destination CRS. If not provided, the source CRS will be used.
        nodata (float): Nodata value for the destination raster. If not provided, the nodata value will be retrieved from the source raster.
        num_threads (int): Number of threads to use for parallel processing. If not provided, set to the number of CPU cores minus 2.
        name (str): Name of the output :class:`xarray:xarray.DataArray`.
        dem_path (:any:`AnyPathStrType`): Path to the DEM, only used if the raster carries RPCs.
        extent (gpd.GeoDataFrame): Extent used to subset the DEM, only used if the raster carries RPCs.
        vcrs (str | int): Vertical CRS of the DEM, only used if the raster carries RPCs. Can be automatically deduced in some cases (COPDEM, etc.). Better to set it to be sure.
        caching_folder (:any:`AnyPathStrType`): Folder where to cache temporary files. If not provided, a temporary folder will be created and deleted at the end of the process. Only used if the raster carries RPCs.
        **kwargs: Other arguments passed to the DEM preprocessing (only used when the raster carries RPCs).

    Returns:
        xr.DataArray: Reprojected raster

    Examples:

        Example with RPCs (needs a raster carrying RPCs and a DEM, not available offline)

        >>> # Imports
        >>> import logging
        >>> from sertit import AnyPath, logs, rasters
        >>> logs.init_logger(logging.getLogger("sertit"))
        >>>
        >>> # Data (a raster that carries RPCs)
        >>> spot_path = AnyPath("IMG_SPOT7_MS_001_A", "DIM_SPOT7_MS_201602150257025_SEN_1671661101.XML")
        >>> copdem_path = AnyPath("Copernicus_DSM_10_S07_00_E106_00_DEM.tif")
        >>>
        >>> # Reproject (the RPCs are read from the raster itself)
        >>> rpc_reproj = rasters.reproject(spot_path, dem_path=copdem_path, dst_crs="epsg:4326", nodata=0)  # doctest: +SKIP
        [DEBUG] - Orthorectifying data with Copernicus_DSM_10_S07_00_E106_00_DEM.tif
        >>>
        >>> # See if we have a CRS
        >>> rpc_reproj.rst.crs.to_epsg()  # doctest: +SKIP
        4326
        >>>
        >>> # See if the coordinates are correctly set (lon = 106,x, lat = -6,x)
        >>> # These coordinates correspond to the tile of the DEM in input (S07_00_E106_00)
        >>> rpc_reproj.coords  # doctest: +SKIP
        Coordinates:
          * x            (x) float64 40kB 106.6 106.6 106.6 106.6 ... 107.0 107.0 107.0
          * y            (y) float64 46kB -6.0 -6.0 -6.0 -6.0 ... -6.421 -6.421 -6.421
          * band         (band) int64 32B 1 2 3 4
            spatial_ref  int64 8B 0

        Example of very simple reprojections

        >>> import tempfile
        >>> import numpy as np
        >>> import rasterio
        >>> tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        >>> raster_path = AnyPath(tmp_dir.name) / "raster.tif"
        >>> with rasterio.open(
        ...     str(raster_path), "w", driver="GTiff", dtype="uint8",
        ...     width=3, height=3, count=1, crs="EPSG:4326",
        ...     transform=rasterio.transform.from_origin(0, 3, 1, 1),
        ... ) as out:
        ...     out.write(np.ones((3, 3), dtype="uint8"), 1)
        >>> xda = read(raster_path)
        >>>
        >>> # Reproject to change the pixel size of the raster
        >>> reproject(xda, pixel_size=0.5).rst.shape
        (6, 6)
        >>>
        >>> # Reproject to a specific shape
        >>> reproject(xda, shape=(5, 5)).rst.shape
        (5, 5)
        >>>
        >>> # Reproject to a specific CRS
        >>> reproject(xda, dst_crs="EPSG:32631").rst.crs.to_epsg()
        32631
    """

    # Get num threads
    if num_threads is None:
        num_threads = perf.get_max_cores()

    tmp_caching_folder = None
    transformer_options = None
    if src_xda.rst.rpcs is not None:
        # Convert to Paths
        dem_path = AnyPath(dem_path)

        # Manage caching folder if needed
        if caching_folder is not None:
            caching_folder = AnyPath(caching_folder)
        else:
            tmp_caching_folder = TemporaryDirectory()
            caching_folder = AnyPath(tmp_caching_folder.name)

        # Get src crs (check that)
        src_crs = src_xda.rst.crs
        if not src_crs:
            # RPCs are always in 4326 by convention
            # https://rasterio.readthedocs.io/en/latest/topics/reproject.html#reprojecting-with-other-georeferencing-metadata
            src_crs = EPSG_4326

            # CRS has to be set for rioxarray
            src_xda.rst.set_crs(src_crs)

        # RPC_DEM doesn't work with cloud-based DEM
        dem_path = __preprocess_dem(dem_path, extent, caching_folder, vcrs, **kwargs)

        # Update GDAL parameters
        transformer_options = __rpc_gdal_options(dem_path)

    try:
        reprojected_xda = src_xda.rst.reproject(
            crs=dst_crs,
            res=pixel_size,
            grid_size=shape,
            nodata=nodata,
            resampling=resampling,
            transformer_options=transformer_options,
            silent=False,
            n_threads=num_threads,
            memory_limit=64,
        )
    except ValueError as ex:
        if "use in-memory" in str(ex):
            LOGGER.warning(ex)
            reprojected_xda = src_xda.compute().rst.reproject(
                crs=dst_crs,
                res=pixel_size,
                grid_size=shape,
                nodata=nodata,
                resampling=resampling,
                transformer_options=transformer_options,
                silent=False,
                n_threads=num_threads,
                memory_limit=64,
            )
        else:
            raise ex

    # Rename DataArray
    if name:
        reprojected_xda = reprojected_xda.rename(name)
        reprojected_xda.attrs["long_name"] = name

    if tmp_caching_folder is not None:
        tmp_caching_folder.cleanup()

    return reprojected_xda


def __preprocess_dem(
    dem_path: AnyPathType,
    src_extent: gpd.GeoDataFrame | None,
    caching_folder: AnyPathType,
    vcrs: str | int | None = None,
    **kwargs,
) -> AnyPathType:
    """
    # Caching #
    RPC_DEM doesn't work with cloud-based DEM
    Read it to the extent of the product and save it on disk

    # Adjusting #
    Make sure DEM's height is relative to an ellipsoid
    https://stereopipeline.readthedocs.io/en/latest/next_steps.html#conv-to-ellipsoid
    A DEM relative to a geoid/areoid must be converted so that its heights are relative to an ellipsoid. This must be done for any Copernicus and SRTM DEMs.

    Args:
        dem_path (:any:`AnyPathType`): DEM path
        src_extent (gpd.GeoDataFrame): Source extent
        caching_folder (:any:`AnyPathType`): Folder where to cache the DEM
        vcrs (str | int): Vertical CRS to use. "Ellipsoid", "EGM08", "EGM96" or EPSG code

    Returns:
        AnyPathType: Path to the cached DEM
    """
    LOGGER.debug(f"Orthorectifying data with {dem_path}")

    # -- Manage vertical CRS --
    ellipsoid_dem_path = caching_folder / f"{dem_path.stem}_ellipsoid{dem_path.suffix}"
    if not ellipsoid_dem_path.is_file():
        windowed_dem_path = (
            caching_folder / f"{dem_path.stem}_windowed{dem_path.suffix}"
        )
        if not windowed_dem_path.is_file():
            LOGGER.debug("Subset the DEM to the extent of your data")
            write(
                # Don't chunk on reading if it's to write on disk directly
                read(dem_path, window=src_extent, chunks=None),
                windowed_dem_path,
                dtype=np.float32,
                driver="GTiff",
            )
        else:
            windowed_dem_path = dem_path

        import xdem

        LOGGER.debug("Creating new DEM object with input vertical CRS")
        dem = xdem.DEM(str(windowed_dem_path), vcrs=vcrs)

        # Set vertical CRS
        if dem.vcrs is None:
            # Try to automatically detect DEM VCRS (if we got here, it's that the automatic procedure coming from xdem has failed)
            dem_name = path.get_filename(dem_path)

            # COPDEM30 is largely used in Sertit
            if "Copernicus" in dem_name or "COPDEM" in dem_name:
                dem.set_vcrs("EGM08")

        if dem.vcrs is None:  # pragma: no cover
            LOGGER.warning(
                "Impossible to detect vertical CRS of your DEM. Orthorectification may be inaccurate. If needed, pass 'vcrs' to the function to adjust."
            )
            ellipsoid_dem_path = windowed_dem_path
        else:
            # Convert to ellipsoid vertical CRS
            LOGGER.debug(
                "Convert the DEM to Ellipsoid vertical coordinate reference system."
            )
            dem.to_vcrs("Ellipsoid", inplace=True)

            # Save back on disk
            dem.to_file(str(ellipsoid_dem_path))

    # Cache DEM in the end only if needed (i.e. not needed if vertically reprojected)
    if path.is_cloud_path(ellipsoid_dem_path):
        cached_dem_path = caching_folder / ellipsoid_dem_path.name
        if not cached_dem_path.is_file():
            LOGGER.warning(
                "gdalwarp cannot process DEM stored on cloud with 'RPC_DEM' argument, "
                "hence cloud-stored DEM cannot be used with non-orthorectified DIMAP data. "
                f"(DEM: {dem_path}). "
                "The DEM will be cached before the operation."
            )

            write(
                # Don't chunk on reading if it's to write on disk directly
                read(ellipsoid_dem_path, window=src_extent, chunks=None),
                cached_dem_path,
                dtype=np.float32,
                driver="GTiff",
            )

            LOGGER.debug("DEM cached.")
        ellipsoid_dem_path = cached_dem_path

    return ellipsoid_dem_path


def __rpc_gdal_options(dem_path: AnyPathStrType):
    """
    Add RPC-specific options to the GDAL kwargs (to be passed to rioxarray or rasterio)

    Args:
        dem_path (:any:`AnyPathStrType`): DEM path

    Returns:
        dict: Updated options
    """
    # ------- DEM VALIDITY -------
    # DEM needs to have correct datum (WSG84 ellipsoid and not a geoid datum) -> how to check that?
    # COPDEM-30 is not OK!
    # https://xdem.readthedocs.io/en/stable/vertical_ref.html

    # Set RPC options
    transformer_options = {
        "RPC_DEM": str(dem_path),
        "BIGTIFF": "IF_NEEDED",
    }
    # https://gis.stackexchange.com/questions/328366/gdalwarp-orthorectification-worldview-3-not-using-rpc-projection-properly (says it needs 'error threshold = 0')
    # It seems fixed by default for RPC, i.e. from gdalwarp: https://gdal.org/en/stable/programs/gdalwarp.html#cmdoption-gdalwarp-et
    # Error threshold for transformation approximation, expressed as a number of source pixels.
    # Defaults to 0.125 pixels unless the RPC_DEM transformer option is specified, in which case an exact transformer, i.e. err_threshold=0, will be used.
    # We are using RPC_DEM so it should be fine

    # DEM nodata
    import rasterio

    with rasterio.open(str(dem_path)) as src:
        dem_nodata = src.nodata

    if dem_nodata is not None:
        transformer_options.update({"RPC_DEM_MISSING_VALUE": str(dem_nodata)})

    # OSR_USE_ETMERC:
    # Warning 1: OSR_USE_ETMERC is a legacy configuration option, which now has only effect when set to NO (YES is the default). Use OSR_USE_APPROX_TMERC=YES instead
    # kwargs.update(
    #     {
    #         "OSR_USE_ETMERC": "YES",
    #     }
    # )

    # Other threads found on RPC reprojection
    # https://gis.stackexchange.com/questions/456358/run-gdalwarp-to-rectify-a-raster-rpc-embedded-with-dem-but-got-error-too-many

    return transformer_options
