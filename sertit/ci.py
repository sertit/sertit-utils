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
CI tools
"""

from __future__ import annotations

import contextlib
import filecmp
import logging
import pprint
from doctest import Example
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from lxml import etree, html
from lxml.doctestcompare import LHTMLOutputChecker, LXMLOutputChecker

try:
    import geopandas as gpd
    from geopandas.testing import assert_geoseries_equal
    from shapely.testing import assert_geometries_equal
except ModuleNotFoundError:  # pragma: no cover
    gpd = None
    assert_geoseries_equal = None
    assert_geometries_equal = None

from sertit import AnyPath, dask, files, path, rasters, s3, utils
from sertit.logs import SU_NAME

if TYPE_CHECKING:
    from sertit.types import (
        AnyPathStrType,
        AnyVectorType,
        AnyXrDataStructure,
        GeoDataFrame,
    )

LOGGER = logging.getLogger(SU_NAME)

# Alias for compatibility (don't deprecate them)
AWS_ACCESS_KEY_ID = s3.AWS_ACCESS_KEY_ID
AWS_SECRET_ACCESS_KEY = s3.AWS_SECRET_ACCESS_KEY
AWS_S3_ENDPOINT = s3.AWS_S3_ENDPOINT


def assert_val(val_1: Any, val_2: Any, field: str) -> None:
    """
    Compare two values corresponding to a field

    Args:
        val_1 (Any): Value 1
        val_2 (Any): Value 2
        field (str): Field to compare
    """
    desc = f"{field} incoherent:\n{val_1} != {val_2}"

    test_done = False

    # Manage None as value
    if val_2 is None or val_1 is None:
        assert val_1 is val_2, desc
        test_done = True
    else:
        with contextlib.suppress(TypeError):
            if np.isnan(val_1).all() or np.isnan(val_2).all():
                assert np.isnan(val_1).all() and np.isnan(val_2).all(), desc
                test_done = True

        if not test_done and isinstance(val_1, (str, type)):
            with contextlib.suppress(Exception):
                assert np.dtype(val_1) == np.dtype(val_2), desc
                test_done = True

        if not test_done:
            with contextlib.suppress(ValueError):
                assert val_1 == val_2, desc
                test_done = True

        if not test_done:
            with contextlib.suppress(ValueError):
                assert all(val_1 == val_2), desc
                test_done = True

        if not test_done:  # pragma: no cover
            # xarray.DataArrayCoordinates are failing
            assert val_1.equals(val_2), desc
            test_done = True

    if not test_done:  # pragma: no cover
        raise AssertionError(
            f"{desc} - Test hasn't been done. Please write an issue about that."
        )


def assert_field(dict_1: dict[Any, Any], dict_2: dict[Any, Any], field: str) -> None:
    """
    Compare two fields of a dictionary

    Args:
        dict_1 (dict): Dict 1
        dict_2 (dict): Dict 2
        field (str): Field to compare
    """
    assert_val(dict_1[field], dict_2[field], field)


def assert_files_equal(file_1: AnyPathStrType, file_2: AnyPathStrType):
    """
    Assert that two files are equal by hashing their content

    Args:
        file_1 (str): Path to file 1
        file_2 (str): Path to file 2
    """
    with AnyPath(file_1).open("r") as f1, AnyPath(file_2).open("r") as f2:
        assert files.hash_file_content(f1.read()) == files.hash_file_content(f2.read())


def assert_meta(
    meta_1: dict[str, Any], meta_2: dict[str, Any], tf_precision: float = 1e-9
):
    """
    Compare rasterio metadata

    Args:
        meta_1 (dict): Metadata 1
        meta_2 (dict): Metadata 2
        tf_precision (float): Transform precision (in transform units)
    """
    # Driver
    assert_field(meta_1, meta_2, "driver")
    assert_field(meta_1, meta_2, "dtype")
    assert_field(meta_1, meta_2, "nodata")
    assert_field(meta_1, meta_2, "width")
    assert_field(meta_1, meta_2, "height")
    assert_field(meta_1, meta_2, "count")
    assert_field(meta_1, meta_2, "crs")

    assert meta_1["transform"].almost_equals(
        meta_2["transform"], precision=tf_precision
    ), f"transform incoherent:\n{meta_1['transform']}\n!=\n{meta_2['transform']}"


@utils.requires(("rasterio", "geo"))
def assert_raster_equal(path_1: AnyPathStrType, path_2: AnyPathStrType) -> None:
    """
    Assert that two rasters are equal.

    Useful for pytests.

    Args:
        path_1 (:any:`AnyPathStrType`): Raster 1
        path_2 (:any:`AnyPathStrType`): Raster 2

    Example:
        >>> path = r"CI/DATA/rasters/raster.tif"
        >>> assert_raster_equal(path, path)
        >>> # Raises an AssertionError if something goes wrong
    """
    import rasterio

    with rasterio.open(str(path_1)) as ds_1, rasterio.open(str(path_2)) as ds_2:
        # Metadata
        assert_meta(ds_1.meta, ds_2.meta)

        # Assert equal
        np.testing.assert_array_equal(ds_1.read(), ds_2.read())


@utils.requires(("rasterio", "geo"))
def assert_raster_almost_equal(
    path_1: AnyPathStrType, path_2: AnyPathStrType, decimal=7
) -> None:
    """
    Assert that two rasters are almost equal.
    (everything is equal except the transform and the arrays that are almost equal)

    Accepts an offset of :code:`1E{decimal}` on the array and a precision of 10^-{decimal} on the transform

    Useful for pytests.

    Args:
        path_1 (:any:`AnyPathStrType`): Raster 1
        path_2 (:any:`AnyPathStrType`): Raster 2
        decimal (int): Number of decimal

    Example:
        >>> path = r"CI/DATA/rasters/raster.tif"
        >>> path2 = r"CI/DATA/rasters/raster_almost.tif"
        >>> assert_raster_almost_equal(path, path2)
        >>> # Raises an AssertionError if something goes wrong
    """
    import rasterio

    with rasterio.open(str(path_1)) as ds_1, rasterio.open(str(path_2)) as ds_2:
        # Metadata
        assert_meta(ds_1.meta, ds_2.meta, tf_precision=10**-decimal)

        # Assert almost equal
        errors = []
        for i in range(ds_1.count):
            desc = (
                f": {ds_1.descriptions[i]}" if ds_1.descriptions[i] is not None else ""
            )
            LOGGER.info(f"Checking Band {i + 1}{desc}")
            try:
                marr_1 = ds_1.read(i + 1, masked=True)
                marr_2 = ds_2.read(i + 1, masked=True)

                # Set nodata
                marr_1 = np.where(marr_1.mask, np.nan, marr_1)
                marr_2 = np.where(marr_2.mask, np.nan, marr_2)
                np.testing.assert_array_almost_equal(marr_1, marr_2, decimal=decimal)
            except AssertionError as ex:
                text = f"Band {i + 1}{desc} failed; {ex}"
                errors.append(text)
                LOGGER.error(text, exc_info=True)

        if errors:
            raise AssertionError(errors)


@utils.requires(("rasterio", "geo"))
def assert_raster_almost_equal_magnitude(
    path_1: AnyPathStrType, path_2: AnyPathStrType, decimal=2
) -> None:
    """
    Assert that two rasters are almost equal, with the decimal taken on the scientific representation of the array.
    (everything is equal except the transform and the arrays that are almost equal)

    Accepts an offset of :code:`1E{decimal}` on the array divided by the order of magnitude of the array and a precision of 10^-{decimal} on the transform

    i.e. ``decimal=2, mean(array) = 15.2, true = 13.2687, false = 13.977, comparison: 1.32687, false <-> 1.3977 => false (2 != 9)``

    Useful for pytests.

    Args:
        path_1 (:any:`AnyPathStrType`): Raster 1
        path_2 (:any:`AnyPathStrType`): Raster 2
        decimal (int): Number of decimal

    Example:
        >>> path = r"CI/DATA/rasters/raster.tif"
        >>> path2 = r"CI/DATA/rasters/raster_almost.tif"
        >>> assert_raster_almost_equal_magnitude(path, path2)
        >>> # Raises an AssertionError if something goes wrong
    """
    import rasterio

    with rasterio.open(str(path_1)) as ds_1, rasterio.open(str(path_2)) as ds_2:
        # Metadata
        assert_meta(ds_1.meta, ds_2.meta, tf_precision=10**-decimal)

        # Assert almost equal
        errors = []
        for i in range(ds_1.count):
            desc = (
                f": {ds_1.descriptions[i]}" if ds_1.descriptions[i] is not None else ""
            )
            LOGGER.info(f"Checking Band {i + 1}{desc}")
            try:
                marr_1 = ds_1.read(i + 1, masked=True)
                marr_2 = ds_2.read(i + 1, masked=True)

                # Set nodata
                marr_1 = np.where(marr_1.mask, np.nan, marr_1)
                marr_2 = np.where(marr_2.mask, np.nan, marr_2)

                # Check if arrays are identical (including NaN positions)
                # If true, don't compute the magnitude (faster)
                if np.array_equal(marr_1, marr_2, equal_nan=True):
                    continue

                # Get non-NaN values for magnitude calculation
                valid_mask_1 = ~np.isnan(marr_1)
                valid_mask_2 = ~np.isnan(marr_2)

                # If all values are NaN, arrays should be identical
                if not np.any(valid_mask_1):
                    if not np.array_equal(marr_1, marr_2, equal_nan=True):
                        raise AssertionError("All-NaN arrays are not identical")
                    continue

                # Calculate magnitude using valid (non-NaN) values only
                valid_values_1 = marr_1[valid_mask_1]
                valid_values_2 = marr_2[valid_mask_2]

                # Use the median of valid values for magnitude calculation
                median_val = np.median(np.abs(valid_values_1))

                if median_val == 0:
                    magnitude = 0
                else:
                    magnitude = np.floor(np.log10(median_val))
                    if np.isinf(magnitude) or np.isnan(magnitude):
                        magnitude = 0

                # Create arrays for comparison (preserve NaN values)
                comparison_arr_1 = np.full_like(marr_1, np.nan)
                comparison_arr_2 = np.full_like(marr_2, np.nan)

                # Only compare valid values with magnitude adjustment
                comparison_arr_1[valid_mask_1] = valid_values_1 / (10**magnitude)
                comparison_arr_2[valid_mask_2] = valid_values_2 / (10**magnitude)

                np.testing.assert_array_almost_equal(
                    comparison_arr_1,
                    comparison_arr_2,
                    decimal=decimal,
                )

            except AssertionError:
                text = f"Band {i + 1}{desc} failed"
                errors.append(text)
                LOGGER.error(text, exc_info=True)

        if errors:
            raise AssertionError(errors)


@utils.requires(("rasterio", "geo"))
def assert_raster_max_mismatch(
    path_1: AnyPathStrType,
    path_2: AnyPathStrType,
    max_mismatch_pct=0.5,
    decimal=-1,
) -> None:
    """
    Assert that two rasters are almost equal.
    (everything is equal except the transform and the arrays that are almost equal)

    Accepts an offset of :code:`1E{decimal}` on the array and a precision of 10^-9 on the transform

    Useful for pytests.

    Args:
        path_1 (:any:`AnyPathStrType`): Raster 1
        path_2 (:any:`AnyPathStrType`): Raster 2
        max_mismatch_pct (float): Maximum percentage of mismatching elements
        decimal (int): Number of decimals to round the arrays to, to consider them equal.
            Set it to -1 (default) to disable rounding.

    Example:
        >>> path = r"CI/DATA/rasters/raster.tif"
        >>> path2 = r"CI/DATA/rasters/raster_almost.tif"
        >>> assert_raster_max_mismatch(path, path2)
        >>> # Raises an AssertionError if something goes wrong
    """
    import rasterio

    with rasterio.open(str(path_1)) as ds_1, rasterio.open(str(path_2)) as ds_2:
        # Metadata
        assert_meta(ds_1.meta, ds_2.meta)

        # Compute the number of mismatch
        arr_1 = ds_1.read(masked=True)
        arr_2 = ds_2.read(masked=True)

        # Set nodata (to 0 as we will make a diff)
        arr_1 = np.where(arr_1.mask, 0, arr_1)
        arr_2 = np.where(arr_2.mask, 0, arr_2)

        if decimal >= 0:
            arr_1 = np.round(arr_1, decimal)
            arr_2 = np.round(arr_2, decimal)

        diffs = np.abs(arr_1 - arr_2)
        nof_mismatch = np.count_nonzero(diffs)
        nof_elements = ds_1.count * ds_1.width * ds_1.height
        pct_mismatch = nof_mismatch / nof_elements * 100.0
        assert pct_mismatch < max_mismatch_pct, (
            f"Too many mismatches !\n"
            f"Number of mismatches: {nof_mismatch} / {nof_elements},\n"
            f"Percentage of mismatches: {pct_mismatch:0.2f}% > {max_mismatch_pct}%\n"
            f"Mean of mismatches: {np.nanmean(np.where(diffs != 0, diffs, np.nan)):0.2f}"
        )


def assert_dir_equal(path_1: AnyPathStrType, path_2: AnyPathStrType) -> None:
    """
    Assert that two directories are equal.

    Useful for pytests.

    Args:
        path_1 (str): Directory 1
        path_2 (str): Directory 2

    Example:
        >>> path = r"CI/DATA/rasters"
        >>> assert_dir_equal(path, path)
        >>> # Raises an AssertionError if something goes wrong
    """
    path_1 = AnyPath(path_1)
    path_2 = AnyPath(path_2)
    assert path_1.is_dir(), f"{path_1} is not a directory!"
    assert path_2.is_dir(), f"{path_2} is not a directory!"

    if path.is_cloud_path(path_1) or path.is_cloud_path(path_2):
        # Cloud paths have no local fspath filecmp.dircmp can scan (it raises on
        # "s3://..."): compare top-level children by name via iterdir() instead
        def _children(p):
            return [
                AnyPath(c).name
                for c in AnyPath(p).iterdir()
                # Skip S3 directory marker objects (neither file nor dir)
                if AnyPath(c).is_dir() or AnyPath(c).is_file()
            ]

        files_1 = _children(path_1)
        files_2 = _children(path_2)

        for f1 in files_1:
            assert f1 in files_2, (
                f"File missing!\n{f1} not in {pprint.pformat(files_2)}"
            )

        for f2 in files_2:
            assert f2 in files_1, (
                f"File missing!\n{f2} not in {pprint.pformat(files_1)}"
            )
    else:
        dcmp = filecmp.dircmp(str(path_1), str(path_2))
        assert dcmp.left_only == [], (
            f"More files in {path_1}!\n{pprint.pformat(list(dcmp.left_only))}"
        )
        assert dcmp.right_only == [], (
            f"More files in {path_2}!\n{pprint.pformat(list(dcmp.right_only))}"
        )


def _prepare_geoms(
    geom_1: AnyVectorType,
    geom_2: AnyVectorType,
    ignore_z: bool = True,
    ignore_order: bool = True,
) -> tuple[GeoDataFrame, GeoDataFrame]:
    """
    Prepare geometries before testing

    Args:
        geom_1 (:any:`AnyVectorType`): Geometry 1
        geom_2 (:any:`AnyVectorType`): Geometry 2
        ignore_z (bool): Ignore Z coordinate
        ignore_order (bool): Ignore the order of the features. True by default,
            meaning the geometries will be re-sorted and the index reset.

    Returns:
        Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]: Prepared geometries
    """
    try:
        from sertit import vectors
    except ModuleNotFoundError as ex:  # pragma: no cover
        raise ModuleNotFoundError(
            "Please install 'rasterio' and 'geopandas' to use the 'vectors' package."
        ) from ex

    # Read geometries (and convert it to GeoDataFrame)
    geom_1 = vectors.read(geom_1)
    geom_2 = vectors.read(geom_2)

    if ignore_order:
        geom_1 = geom_1.sort_values(by=["geometry"]).reset_index(drop=True)
        geom_2 = geom_2.sort_values(by=["geometry"]).reset_index(drop=True)

    if ignore_z:
        geom_1.geometry = geom_1.geometry.force_2d()
        geom_2.geometry = geom_2.geometry.force_2d()

    return geom_1, geom_2


@utils.requires(("geopandas", "geo"))
def assert_geom_equal(
    geom_1: AnyVectorType,
    geom_2: AnyVectorType,
    ignore_z: bool = True,
    ignore_order: bool = True,
) -> None:
    """
    Assert that two geometries are equal
    (do not check equality between geodataframe as they may differ on other fields).

    Useful for pytests.

    Args:
        geom_1 (:any:`AnyVectorType`): Geometry 1
        geom_2 (:any:`AnyVectorType`): Geometry 2
        ignore_z (bool): Ignore Z coordinate
        ignore_order (bool): Ignore the order of the features. True by default,
            meaning the geometries will be re-sorted and the index reset.

    Warning:
        Only checks:
         - valid geometries
         - length of :class:`geopandas:geopandas.GeoDataFrame`
         - CRS

    Example:
        >>> path = r"CI/DATA/vectors/aoi.geojson"
        >>> assert_geom_equal(path, path)
        >>> # Raises an AssertionError if something goes wrong
    """
    geom_1, geom_2 = _prepare_geoms(
        geom_1, geom_2, ignore_z=ignore_z, ignore_order=ignore_order
    )
    assert_geoseries_equal(geom_1.geometry, geom_2.geometry, normalize=True)  # ty: ignore[not-callable]


@utils.requires(("geopandas", "geo"))
def assert_geom_almost_equal(
    geom_1: AnyVectorType,
    geom_2: AnyVectorType,
    decimal: int | Literal["auto"] = "auto",
    ignore_z: bool = True,
    ignore_order: bool = True,
) -> None:
    """
    Assert that two geometries are equal
    (do not check equality between geodataframe as they may differ on other fields).

    Useful for pytests.

    Args:
        geom_1 (:any:`AnyVectorType`): Geometry 1
        geom_2 (:any:`AnyVectorType`): Geometry 2
        decimal (int): Number of decimals. Set it to :code:`auto` to manage the decimals
            automatically in projected or geographic CRS. 9 decimals for degrees, 3 for meters.
        ignore_z (bool): Ignore Z coordinate
        ignore_order (bool): Ignore the order of the features. True by default,
            meaning the geometries will be re-sorted and the index reset.

    Warning:
        Only checks:
         - valid geometries
         - length of :class:`geopandas:geopandas.GeoDataFrame`
         - CRS

    Example:
        >>> path = r"CI/DATA/vectors/aoi.geojson"
        >>> assert_geom_almost_equal(path, path)
        >>> # Raises an AssertionError if something goes wrong
    """
    geom_1, geom_2 = _prepare_geoms(
        geom_1, geom_2, ignore_z=ignore_z, ignore_order=ignore_order
    )
    # Check length
    assert len(geom_1) == len(geom_2), (
        f"Non equal geometry lengths!\n{len(geom_1)} != {len(geom_2)}"
    )

    # Check CRS
    assert geom_1.crs == geom_2.crs, (
        f"Non equal geometry CRS!\n{geom_1.crs} != {geom_2.crs}"
    )

    # Manage decimals
    if decimal == "auto":
        if geom_1.crs.is_projected:
            decimal = 3
            LOGGER.debug(f"CRS is projected, using {decimal} decimals")
        else:
            decimal = 9
            LOGGER.debug(f"CRS is geographic, using {decimal} decimals")

    # Loop on geometries
    for idx in range(len(geom_1)):
        curr_geom_1 = geom_1.geometry.iat[idx]
        curr_geom_2 = geom_2.geometry.iat[idx]

        # If valid geometries, assert that the both are equal
        if curr_geom_1.is_valid and curr_geom_2.is_valid:
            try:
                assert curr_geom_1.equals_exact(curr_geom_2, tolerance=10**-decimal), (
                    f"Non equal geometries!\n{curr_geom_1} != {curr_geom_2}"
                )
            except AssertionError:
                # This functions tests differently than equals
                assert_geometries_equal(  # ty: ignore[not-callable]
                    curr_geom_1,
                    curr_geom_2,
                    tolerance=10**-decimal,
                    equal_none=False,
                    equal_nan=False,
                    normalize=True,
                )


def assert_dim_file_equal(path_1: AnyPathStrType, path_2: AnyPathStrType) -> None:
    """
    Assert that two .dim files are equal.

    Useful for pytests.

    Args:
        path_1 (:any:`AnyPathStrType`): Raster 1
        path_2 (:any:`AnyPathStrType`): Raster 2


    Example:
        >>> path = r"CI/DATA/rasters/raster.dim"
        >>> assert_dim_file_equal(path, path)
        >>> # Raises an AssertionError if something goes wrong
    """
    # TODO : Add Checking if .dim
    list_img_path_1: Any = rasters.get_dim_img_path(path_1, get_list=True)
    list_img_path_2: Any = rasters.get_dim_img_path(path_2, get_list=True)

    assert len(list_img_path_1) == len(list_img_path_2), (
        f"Files don't have the same number of bands!\n{len(list_img_path_1)} != {len(list_img_path_2)}"
    )
    assert sorted([img_file.name for img_file in list_img_path_1]) == sorted(
        [img_file.name for img_file in list_img_path_2]
    ), (
        f"Bands are not the same!\n{sorted([img_file.name for img_file in list_img_path_1])} != {sorted([img_file.name for img_file in list_img_path_2])}"
    )

    if len(list_img_path_1) == 1:
        out_raster = list_img_path_1[0]
        expected_raster = list_img_path_2[0]
        assert_raster_equal(expected_raster, out_raster)

    else:
        list_img_path_1.sort()
        list_img_path_2.sort()
        for i in range(len(list_img_path_1)):
            out_raster = list_img_path_1[i]
            expected_raster = list_img_path_2[i]
            assert_raster_equal(expected_raster, out_raster)


def assert_xml_equal(xml_elem_1: etree._Element, xml_elem_2: etree._Element) -> None:
    """
    Assert that two XML files (as etree Elements) are equal.

    -> Useful for pytests.

    Args:
        xml_elem_1 (etree._Element): 1st Element
        xml_elem_2 (etree._Element): 2nd Element
    """
    str_1 = etree.tostring(xml_elem_1, encoding="unicode")
    str_2 = etree.tostring(xml_elem_2, encoding="unicode")
    checker = LXMLOutputChecker()
    if not checker.check_output(str_1, str_2, 0):
        message = checker.output_difference(Example("", str_1), str_2, 0)
        raise AssertionError(message)


def assert_html_equal(xml_elem_1: etree._Element, xml_elem_2: etree._Element) -> None:
    """
    Assert that two XML files (as etree Elements) are equal.

    -> Useful for pytests.

    Args:
        xml_elem_1 (etree._Element): 1st Element
        xml_elem_2 (etree._Element): 2nd Element
    """
    str_1 = html.tostring(xml_elem_1, encoding="unicode")
    str_2 = html.tostring(xml_elem_2, encoding="unicode")
    checker = LHTMLOutputChecker()
    if not checker.check_output(str_1, str_2, 0):
        message = checker.output_difference(Example("", str_1), str_2, 0)
        raise AssertionError(message)


def assert_xr_encoding_attrs(
    xda_1: AnyXrDataStructure,
    xda_2: AnyXrDataStructure,
    unchecked_attr: list[str] | str | None = None,
):
    """
    Assert that the attributes and the encoding of :class:`xarray:xarray.DataArray`/set are the same

    Args:
        xda_1 (:any:`AnyXrDataStructure`): First xarray
        xda_2 (:any:`AnyXrDataStructure`): Second xarray
        unchecked_attr (list | str): Don't check this list of attributes
    """

    def __check_key(dict_base, dict_other, key, unchecked_attr, other_dict_name):
        try:
            if not key.startswith("_") and key not in unchecked_attr:
                base_val = dict_base[key]
                other_val = dict_other[key]

                # Remove warpedVRT from source, i.e.:
                # AssertionError: source is different!
                # dict_base[key]='s3://sertit-ci/sertit_utils/DATA/rasters/raster.tif'
                # != dict_other[key]='WarpedVRT(s3://sertit-ci/sertit_utils/DATA/rasters/raster.tif)'
                if key == "source":
                    if "WarpedVRT" in base_val:
                        base_val = base_val.replace("WarpedVRT", "")[1:-1]
                    if "WarpedVRT" in other_val:
                        other_val = other_val.replace("WarpedVRT", "")[1:-1]

                assert base_val == other_val, (
                    f"{key} is different! {dict_base[key]=} != {dict_other[key]=}"
                )
        except KeyError as exc:
            raise AssertionError(
                f"Missing {exc} key in {other_dict_name}. Value should be: {dict_base[key]}."
            ) from exc

    if unchecked_attr is None:
        unchecked_attr = []
    elif not isinstance(unchecked_attr, list):
        unchecked_attr = [unchecked_attr]

    if dask.is_chunked(xda_1) or dask.is_computed(xda_2):
        unchecked_attr.append("preferred_chunks")

    try:
        name_1 = xda_1.attrs.get("source", xda_1.name)
    except AttributeError:
        name_1 = "Dataset 1"

    try:
        name_2 = xda_2.attrs.get("source", xda_2.name)
    except AttributeError:
        name_2 = "Dataset 2"

    # Attributes
    try:
        LOGGER.debug(
            f"Checking {len(set(xda_1.attrs.keys()) | set(xda_2.attrs.keys()))} attributes."
        )
        assert xda_1.attrs == xda_2.attrs
    except AssertionError:
        for key, _ in xda_1.attrs.items():
            __check_key(
                dict_base=xda_1.attrs,
                dict_other=xda_2.attrs,
                key=key,
                unchecked_attr=unchecked_attr,
                other_dict_name=f"{name_2}'s attributes",
            )

        for key, _ in xda_2.attrs.items():
            __check_key(
                dict_base=xda_2.attrs,
                dict_other=xda_1.attrs,
                key=key,
                unchecked_attr=unchecked_attr,
                other_dict_name=f"{name_1}'s attributes",
            )

    # Encoding
    try:
        LOGGER.debug(
            f"Checking {len(set(xda_1.encoding.keys()) | set(xda_2.encoding.keys()))} encoding attributes."
        )
        assert xda_1.encoding == xda_2.encoding
    except AssertionError:
        for key, _ in xda_1.encoding.items():
            __check_key(
                dict_base=xda_1.encoding,
                dict_other=xda_2.encoding,
                key=key,
                unchecked_attr=unchecked_attr,
                other_dict_name=f"{name_2}'s encoding",
            )

        for key, _ in xda_2.encoding.items():
            __check_key(
                dict_base=xda_2.encoding,
                dict_other=xda_1.encoding,
                key=key,
                unchecked_attr=unchecked_attr,
                other_dict_name=f"{name_1}'s encoding",
            )


def reduce_verbosity(other_loggers: list[str] | None = None) -> None:
    """
    Reduce verbosity for other loggers (setting them to WARNING)

        Args:
            other_loggers (list): Other loggers to reduce the verbosity of

    """
    loggers = [
        "boto3",
        "botocore",
        "botocore.hooks",
        "botocore.auth",
        "aiobotocore.regions",
        "shapely",
        "shapely.geos",
        "fiona",
        "rasterio",
        "urllib3",
        "s3transfer",
        "pyproj",
        "matplotlib",
        "asyncio",
        "bokeh",
        "numba",
        "distributed",
        "distributed.worker",
        "distributed.scheduler",
        "distributed.nanny",
        "distributed.core",
        "distributed.http.proxy",
        "distributed.batched",
        "s3fs",
        "fsspec",
        "bokeh",
    ]
    if other_loggers:
        loggers += other_loggers

    # Unique logger names
    for logger in list(set(loggers)):
        logging.getLogger(logger).setLevel(logging.WARNING)


def assert_chunked(result: AnyXrDataStructure) -> None:
    """
    Assert the result is still chunked.

    Args:
        result (:any:`AnyXrDataStructure`): Result to check
    """
    assert dask.is_chunked(result), "Your data is not chunked!"


def assert_computed(result: AnyXrDataStructure) -> None:
    """
    Assert the result has been computed (i.e. the xarray structure is not chunked)

    Args:
        result (:any:`AnyXrDataStructure`): Result to check
    """
    assert dask.is_computed(result), "Your data is not computed!"
