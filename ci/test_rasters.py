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
"""Script testing raster functions (with XARRAY)"""

import logging
import os
import shutil

import numpy as np
import pytest
import rasterio
import shapely
import xarray as xr
from rasterio._err import CPLE_AppDefinedError
from rasterio.enums import Resampling

from ci.script_utils import (
    CI_SERTIT_USE_DASK,
    KAPUT_KWARGS,
    assert_chunked_computed,
    dask_env,
    get_output,
    is_not_lazy_yet,
    rasters_path,
    s3_env,
)
from sertit import (
    AnyPath,
    ci,
    dask,
    geometry,
    path,
    rasters,
    rasters_rio,
    unistra,
    vectors,
)
from sertit.rasters import (
    DEG_LAT_TO_M,
    FLOAT_NODATA,
    INT8_NODATA,
    UINT8_NODATA,
    UINT16_NODATA,
)
from sertit.vectors import EPSG_4326

ci.reduce_verbosity()

DEBUG = False


def test_indexes(caplog):
    @s3_env
    @dask_env()
    def test_core():
        l1_path = rasters_path().joinpath("19760712T093233_L1_215030_MSS_stack.tif")
        xda_raw = rasters.read(l1_path, **KAPUT_KWARGS)
        xda_idx = rasters.read(l1_path, indexes=1)

        xr.testing.assert_equal(xda_raw[[0], :], xda_idx)

        xda_idx2 = rasters.read(l1_path, indexes=[3, 2])
        xda_raw2 = np.concatenate((xda_raw.data[[2], :], xda_raw.data[[1], :]))

        with pytest.raises(ValueError):
            rasters.read(l1_path, indexes=0)

        with caplog.at_level(logging.WARNING):
            idx = [4, 5]
            rasters.read(l1_path, indexes=idx)
            assert f"Non-available index: {idx}" in caplog.text

        # Test laziness
        assert_chunked_computed(xda_raw, "Read without index")
        assert_chunked_computed(xda_idx, "Read with one index")
        assert_chunked_computed(xda_idx2, "Read with indices")
        assert_chunked_computed(xda_raw2, "Concatenation")
        import dask

        # Compute only one time for the two arrays
        xda_raw2, xda_idx2 = dask.compute(xda_raw2, xda_idx2)
        np.testing.assert_equal(xda_raw2, xda_idx2)

    test_core()


def get_xda(raster_path, **kwargs):
    return rasters.read(raster_path, **kwargs)


def get_xds(raster_path):
    with rasterio.open(str(raster_path)) as ds:
        # Re-attach the source path's storage options: ds.name is a bare string
        ds_name = path.get_filename(
            AnyPath(ds.name, **getattr(raster_path, "storage_options", {}))
        )
    return xr.Dataset({ds_name: get_xda(raster_path)})


def test_get_nodata_value_from_dtype():
    """Test get_nodata_value_from_dtype function"""
    ci.assert_val(
        rasters.get_nodata_value_from_dtype("uint8"), UINT8_NODATA, "uint8 nodata"
    )
    ci.assert_val(
        rasters.get_nodata_value_from_dtype(np.uint8), UINT8_NODATA, "uint8 nodata"
    )

    ci.assert_val(
        rasters.get_nodata_value_from_dtype("int8"), INT8_NODATA, "int8 nodata"
    )
    ci.assert_val(
        rasters.get_nodata_value_from_dtype(np.int8), INT8_NODATA, "int8 nodata"
    )

    ci.assert_val(
        rasters.get_nodata_value_from_dtype("int"), UINT16_NODATA, "int nodata"
    )
    ci.assert_val(rasters.get_nodata_value_from_dtype(int), UINT16_NODATA, "int nodata")
    ci.assert_val(
        rasters.get_nodata_value_from_dtype(np.uint16), UINT16_NODATA, "int nodata"
    )
    ci.assert_val(
        rasters.get_nodata_value_from_dtype("int32"), UINT16_NODATA, "int nodata"
    )
    ci.assert_val(
        rasters.get_nodata_value_from_dtype(np.uint64), UINT16_NODATA, "int nodata"
    )

    ci.assert_val(
        rasters.get_nodata_value_from_dtype(np.int16), FLOAT_NODATA, "float nodata"
    )
    ci.assert_val(
        rasters.get_nodata_value_from_dtype(np.float32), FLOAT_NODATA, "float nodata"
    )
    ci.assert_val(
        rasters.get_nodata_value_from_dtype(np.float64), FLOAT_NODATA, "float nodata"
    )
    ci.assert_val(
        rasters.get_nodata_value_from_dtype(float), FLOAT_NODATA, "float nodata"
    )
    ci.assert_val(
        rasters.get_nodata_value_from_dtype("float"), FLOAT_NODATA, "float nodata"
    )
    ci.assert_val(
        rasters.get_nodata_value_from_dtype("float64"), FLOAT_NODATA, "float nodata"
    )

    ci.assert_val(
        rasters.get_nodata_value_from_dtype("float16"), FLOAT_NODATA, "unknown nodata"
    )


@s3_env
@dask_env()
def test_rasters_extent(tmp_path, raster_path, ds_name, ds_dtype):
    """"""
    extent_path = rasters_path().joinpath("extent.geojson")
    # Get Extent
    extent = rasters.get_extent(raster_path)
    truth_extent = vectors.read(extent_path)
    ci.assert_geom_equal(extent, truth_extent)

    # any_raster_to_xr_ds with None
    with pytest.raises(ValueError):
        rasters.get_extent(None)


@s3_env
@dask_env()
def test_rasters_footprint(tmp_path, raster_path, ds_name, ds_dtype):
    # Get Footprint
    footprint_path = rasters_path().joinpath("footprint.geojson")
    footprint = rasters.get_footprint(raster_path)
    truth_footprint = vectors.read(footprint_path)
    ci.assert_geom_almost_equal(footprint, truth_footprint)


@s3_env
@dask_env()
def test_read(tmp_path, raster_path, ds_name, ds_dtype):
    """Test read function"""
    # xda, xds
    xda = get_xda(raster_path)
    xds = get_xds(raster_path)

    with rasterio.open(str(raster_path)) as ds:
        # -- Read and test laziness
        assert_chunked_computed(xda, "Native xda")

        # Native resolution
        xda_1 = rasters.read(ds, resolution=ds.res[0])
        assert_chunked_computed(xda_1, "Read with native resolution (x)")

        # Native resolution
        xda_2 = rasters.read(raster_path, resolution=[ds.res[0], ds.res[1]])
        assert_chunked_computed(xda_2, "Read with native resolution (x,y)")

        # Native size
        xda_3 = rasters.read(raster_path, shape=xda_1.rst.shape)
        assert_chunked_computed(xda_3, "Read with native size")

        # Upsampling (reproject)
        xda_4 = rasters.read(raster_path, resolution=ds.res[0] / 2)
        assert_chunked_computed(xda_4, "Read with upsampling")

        # Read a xarray
        xda_5 = rasters.read(xda)
        assert_chunked_computed(xda_5, "Read an already existing xr.DataArray")

        # Downsampling (coarsen)
        xda_6 = rasters.read(raster_path, resolution=ds.res[0] * 2)
        assert_chunked_computed(xda_6, "Read with downsampling")

        # Downsampling (reproject)
        downsampling_factor = 10.01
        xda_7 = rasters.read(raster_path, resolution=ds.res[0] * downsampling_factor)
        assert_chunked_computed(xda_7, "Read with downsampling (reproject)")

        xda_8 = rasters.read(rasters_rio.read(ds))
        ci.assert_val(dask.is_computed(xda_8), True, "Read with tuple")

        # Errors
        with pytest.raises(ValueError):
            rasters.read(raster_path, shape={100: 100})

        with pytest.raises(ValueError):
            rasters.read(raster_path, resolution=[100, 100, 100])
            rasters.read(raster_path, resolution={100: 100})

        # Test shape (link between resolution and size)
        ci.assert_val(xda_4.shape[-2], xda.shape[-2] * 2, "Upsampled width")
        ci.assert_val(xda_4.shape[-1], xda.shape[-1] * 2, "Upsampled height")
        ci.assert_val(xda_6.shape[-2], xda.shape[-2] / 2, "Downsampled width")
        ci.assert_val(xda_6.shape[-1], xda.shape[-1] / 2, "Downsampled height")
        ci.assert_val(
            xda_7.shape[-2],
            round(xda.shape[-2] / downsampling_factor),
            "Downsampled reproj width",
        )
        ci.assert_val(
            xda_7.shape[-1],
            round(xda.shape[-1] / downsampling_factor),
            "Downsampled reproj height",
        )
        with pytest.raises(ValueError):
            rasters.read(ds, resolution=[20, 20, 20])

        # Test dataset integrity
        ci.assert_val(
            xda.shape,
            (ds.count, ds.height, ds.width),
            "xarray DataArray's shape vs rasterio's",
        )
        ci.assert_val(xda.rst.crs, ds.crs, "xarray CRS vs rasterio's")
        ci.assert_val(xda.rst.transform, ds.transform, "xarray transform vs rasterio's")
        ci.assert_val(
            np.dtype(xda.encoding["dtype"]),
            ds_dtype,
            "xarray encoded dtype vs rasterio's",
        )
        ci.assert_val(xda.dtype.kind, "f", "xarray native dtype type")
        ci.assert_val(xda.dtype, "float32", "xarray native dtype")

        ci.assert_val(
            xds[ds_name].shape,
            (ds.count, ds.height, ds.width),
            "xarray Dataset's shape vs rasterio's",
        )

        xr.testing.assert_equal(xda_1, xda_2)
        xr.testing.assert_equal(xda_1, xda_3)
        xr.testing.assert_equal(xda, xda_5)
        xr.testing.assert_equal(
            xda, xda_8
        )  # This compares loaded and unloaded data -> a computation is done

        ci.assert_xr_encoding_attrs(xda, xda_1)
        ci.assert_xr_encoding_attrs(xda, xda_2)
        ci.assert_xr_encoding_attrs(xda, xda_3)
        ci.assert_xr_encoding_attrs(xda, xda_4)
        ci.assert_xr_encoding_attrs(xda, xda_5)
        # Using overviews gives different attributes
        ci.assert_xr_encoding_attrs(
            xda,
            xda_6,
        )
        # Using overviews gives different attributes
        ci.assert_xr_encoding_attrs(
            xda,
            xda_7,
        )
        ci.assert_val(xda_1.encoding["source"], str(raster_path), "raster path")

        # With tuple, additional GTiff attributes are lost
        with pytest.raises(AssertionError):
            ci.assert_xr_encoding_attrs(xda, xda_8)


@s3_env
def test_read_np_vs_dask(raster_path):
    xda = get_xda(raster_path, chunks=None)

    # Should be always lazy
    xda_dask = rasters.read(raster_path, chunks=True)
    ci.assert_chunked(xda_dask), "Read with chunks = True"

    # Test arrays are the same
    xr.testing.assert_equal(xda, xda_dask)
    ci.assert_xr_encoding_attrs(xda, xda_dask, unchecked_attr="preferred_chunks")


@s3_env
@dask_env()
def test_read_as_type(raster_path):
    dtype = "uint8"
    xda = get_xda(raster_path, as_type=dtype)
    assert_chunked_computed(xda, "Read with dtype conversion")
    ci.assert_val(xda.dtype, np.dtype(dtype), "Read dtype")


@s3_env
@dask_env()
def test_read_with_window(tmp_path, raster_path, mask_path):
    """Test read (with window) function"""
    raster_window_path = rasters_path().joinpath("window.tif")

    # Window with native resolution
    xda_window_out = get_output(tmp_path, "test_xda_window.tif", DEBUG)
    xda_window = rasters.read(
        raster_path,
        window=mask_path,
    )
    assert_chunked_computed(xda_window, "Read with a window with native resolution")
    rasters.write(xda_window, xda_window_out, dtype=np.uint8)
    ci.assert_raster_equal(xda_window_out, raster_window_path)


@s3_env
@dask_env()
def test_read_with_window_upsampled(tmp_path, raster_path, mask):
    raster_window_20_path = rasters_path().joinpath("window_20.tif")
    # Window with updated resolution
    xda_window_20_out = get_output(tmp_path, "test_xda_20_window.tif", DEBUG)
    gdf = mask.to_crs(EPSG_4326)
    xda_window_20 = rasters.read(raster_path, window=gdf, resolution=20)
    ci.assert_val(round(xda_window_20.rst.res[0]), 20, "resolution")
    assert_chunked_computed(xda_window_20, "Read with a window with updated resolution")

    rasters.write(xda_window_20, xda_window_20_out, dtype=np.uint8)
    ci.assert_raster_equal(xda_window_20_out, raster_window_20_path)


@s3_env
@dask_env()
def test_read_with_window_outside(tmp_path, raster_path, mask):
    # Window outside the raster
    aoi_outside_path = rasters_path() / "aoi_outside.geojson"
    raster_outside_path = rasters_path() / "window_outside.tif"
    xda_window_outside_out = get_output(tmp_path, "test_xda_window_outside.tif", DEBUG)

    xda_window_outside = rasters.read(raster_path, window=aoi_outside_path)
    ci.assert_val(round(xda_window_outside.rst.res[0]), 30, "resolution")
    assert_chunked_computed(
        xda_window_outside, "Read with a window with updated resolution"
    )

    rasters.write(xda_window_outside, xda_window_outside_out, dtype=np.uint8)
    ci.assert_raster_equal(xda_window_outside_out, raster_outside_path)


@s3_env
@dask_env()
def test_read_with_window_outside_upsampled(tmp_path, raster_path, mask):
    # Window outside the raster
    aoi_outside_path = rasters_path() / "aoi_outside.geojson"
    raster_outside_path = rasters_path() / "window_outside_upsampled.tif"
    xda_window_outside_downsampled_out = get_output(
        tmp_path, "test_xda_window_outside_upsampled.tif", DEBUG
    )

    xda_window_outside_downsampled = rasters.read(
        raster_path, window=aoi_outside_path, resolution=20
    )
    ci.assert_val(round(xda_window_outside_downsampled.rst.res[0]), 20, "resolution")
    assert_chunked_computed(
        xda_window_outside_downsampled, "Read with a window with updated resolution"
    )

    rasters.write(
        xda_window_outside_downsampled,
        xda_window_outside_downsampled_out,
        dtype=np.uint8,
    )
    ci.assert_raster_equal(xda_window_outside_downsampled_out, raster_outside_path)


@s3_env
@dask_env()
def test_read_with_size_and_res(raster_path):
    xda_size_and_res = rasters.read(raster_path, shape=(20, 20), resolution=20)
    ci.assert_val(xda_size_and_res.rst.shape, (20, 20), "shape")
    assert_chunked_computed(
        xda_size_and_res, "Read with a window with updated resolution"
    )


@s3_env
@dask_env()
def test_read_with_none_window(raster_path):
    """Testing with window = None"""
    xr.testing.assert_equal(
        rasters.read(raster_path, window=None), rasters.read(raster_path)
    )


@s3_env
@dask_env()
def test_read_with_non_existing_window(raster_path):
    # Non-existing window
    with pytest.raises(FileNotFoundError):
        rasters.read(
            raster_path,
            window=rasters_path().joinpath("non_existing_window.kml"),
        )


@s3_env
@dask_env()
def test_read_resampling(raster_path, mask):
    """Test read with different resamplings"""
    nearest = rasters.read(
        raster_path, window=mask, resolution=20, resampling=Resampling.nearest
    )
    bilin = rasters.read(
        raster_path, window=mask, resolution=20, resampling=Resampling.bilinear
    )
    bilin2 = rasters.read(
        raster_path, window=mask, resolution=20, resampling=Resampling.bilinear
    )
    cubic = rasters.read(
        raster_path, window=mask, resolution=20, resampling=Resampling.cubic
    )

    xr.testing.assert_equal(bilin, bilin2)

    with pytest.raises(AssertionError):
        xr.testing.assert_equal(nearest, bilin)

    with pytest.raises(AssertionError):
        xr.testing.assert_equal(nearest, cubic)

    with pytest.raises(AssertionError):
        xr.testing.assert_equal(cubic, bilin)


@s3_env
@dask_env()
@pytest.mark.timeout(60, func_only=True)
def test_very_big_file(tmp_path, mask_path):
    """Test read with big files function (should be fast, if not there is something going on...)"""
    dem_path = unistra.get_geodatastore() / "GLOBAL" / "EUDEM_v2" / "eudem_wgs84.tif"
    aoi_path = rasters_path() / "DAX.shp"
    with rasterio.open(str(dem_path)) as ds:
        dem_res = ds.res[0]  # noqa
        dem_crs = ds.crs  # noqa

    aoi = vectors.read(aoi_path)
    cropped = rasters.crop(rasters.read(dem_path, window=aoi), aoi, nodata=0)
    assert_chunked_computed(cropped, "Crop (big file)")


@s3_env
@dask_env()
@pytest.mark.parametrize(
    ("dtype", "nodata_val"),
    [
        pytest.param(np.uint8, UINT8_NODATA),
        pytest.param(np.int8, INT8_NODATA),
        pytest.param(np.uint16, UINT16_NODATA),
        pytest.param(np.int16, FLOAT_NODATA),
        pytest.param(np.uint32, UINT16_NODATA),
        pytest.param(np.int32, UINT16_NODATA),
        pytest.param(np.float32, FLOAT_NODATA),
        pytest.param(np.float64, FLOAT_NODATA),
    ],
)
def test_write(dtype, nodata_val, tmp_path, raster_path):
    """Test write (global check + cogs) function"""
    xda = get_xda(raster_path)
    dtype_str = dtype.__name__

    test_path = get_output(
        tmp_path, f"test_nodata_{dtype_str}.tif", debug=DEBUG, dask_folders=True
    )
    test_cog_path = get_output(
        tmp_path, f"test_cog_{dtype_str}.tif", debug=DEBUG, dask_folders=True
    )
    test_cog_no_dask_path = get_output(
        tmp_path, f"test_cog_no_dask{dtype_str}.tif", debug=DEBUG, dask_folders=True
    )

    # Force negative value if possible
    if "uint" not in dtype_str:
        xda.data[:, 0, -1] = -3

    # -------------------------------------------------------------------------------------------------
    # Test GeoTiffs
    rasters.write(xda, test_path, dtype=dtype, **KAPUT_KWARGS)
    _test_raster_after_write(test_path, dtype, nodata_val)

    # -------------------------------------------------------------------------------------------------
    # Test COGs
    if dtype not in [np.int8]:
        rasters.write(
            xda,
            test_cog_path,
            dtype=dtype,
            driver="COG",
            **KAPUT_KWARGS,
        )
        _test_raster_after_write(test_cog_path, dtype, nodata_val)

    # -------------------------------------------------------------------------------------------------
    # COGs without dask
    if dtype not in [np.int8]:
        rasters.write(
            xda,
            test_cog_no_dask_path,
            dtype=dtype,
            driver="COG",
            write_cogs_with_dask=False,
            **KAPUT_KWARGS,
        )
        _test_raster_after_write(test_cog_no_dask_path, dtype, nodata_val)


@s3_env
# @dask_env() issue with dask...
def test_write_zarr(tmp_path, raster_path):
    # test zarr
    xda = get_xda(raster_path, chunks=None)
    zarr_path = get_output(tmp_path, "z.zarr", DEBUG)
    rasters.write(xda, output_path=zarr_path, driver="Zarr")
    xr.testing.assert_equal(xda, rasters.read(zarr_path, driver="Zarr"))


@s3_env
@dask_env()
def test_write_basic(tmp_path, raster_path, ds_dtype):
    """Test write (basic) function"""

    # xda, xds
    xda = get_xda(raster_path)
    xds = get_xds(raster_path)

    # DataArray
    xda_out = get_output(tmp_path, "test_xda.tif", DEBUG)
    rasters.write(xda, xda_out, dtype=ds_dtype)
    assert os.path.isfile(xda_out)

    # Dataset
    xds_out = get_output(tmp_path, "test_xds.tif", DEBUG)
    rasters.write(xds, xds_out, dtype=ds_dtype)
    assert os.path.isfile(xds_out)

    # Tests
    ci.assert_raster_equal(raster_path, xda_out)
    ci.assert_raster_equal(raster_path, xds_out)


@s3_env
@dask_env()
def test_write_same(tmp_path, raster_path):
    """Test write (same) function"""
    # xda
    nodata = 255
    dtype = np.dtype("uint8")
    xda = get_xda(raster_path)
    xda.rst.set_nodata(nodata)
    xda_copy = xda.copy(deep=True)
    ci.assert_val(xda_copy.dtype.kind, "f", "Source dtype")

    # Before writing
    xr.testing.assert_equal(xda, xda_copy)
    ci.assert_val(xda.rst.nodata, nodata, "nodata")

    # DataArray
    xda_out = get_output(tmp_path, "test_xda.tif", DEBUG)
    rasters.write(xda, xda_out, dtype=dtype, nodata=nodata)

    # After writing
    ci.assert_val(xda.rst.nodata, nodata, "nodata of the original")
    ci.assert_val(xda_copy.rst.nodata, nodata, "nodata of the copy")
    ci.assert_val(
        xda.rst.dtype, xda_copy.rst.dtype, f"dtypes (writing dtype is {dtype.name})"
    )
    xr.testing.assert_equal(xda, xda_copy)


@s3_env
@dask_env()
def test_write_png(tmp_path, raster_path):
    """Test write (PNG) function"""

    # Just test if this doesn't fail
    xda_out = get_output(tmp_path, "test_xda.png", DEBUG)
    rasters.write(get_xda(raster_path), xda_out, dtype="uint8", driver="PNG")


@s3_env
@dask_env()
def test_write_dask(tmp_path, raster_path, ds_dtype):
    """Test write (basic) function"""
    # xda, xds
    xda = get_xda(raster_path)
    xds = get_xds(raster_path)

    # DataArray
    xda_out = get_output(tmp_path, "test_xda.tif", DEBUG)
    delayed_1 = rasters.write(xda, xda_out, dtype=ds_dtype, compute=False)

    # Dataset
    xds_out = get_output(tmp_path, "test_xds.tif", DEBUG)
    delayed_2 = rasters.write(xds, xds_out, dtype=ds_dtype, compute=False)

    import dask

    # Compute only one time for the two arrays
    dask.compute(delayed_1, delayed_2)
    assert os.path.isfile(xda_out)
    assert os.path.isfile(xds_out)

    # Tests
    ci.assert_raster_equal(raster_path, xda_out)
    ci.assert_raster_equal(raster_path, xds_out)


@s3_env
@dask_env()
def test_mask(tmp_path, raster_path, mask):
    """Test mask function"""
    # xda, xds
    xda = get_xda(raster_path)
    xds = get_xds(raster_path)

    # DataArray
    xda_masked = get_output(tmp_path, "test_mask_xda.tif", DEBUG)
    mask_xda = rasters.mask(xda, mask.geometry, **KAPUT_KWARGS)
    assert_chunked_computed(mask_xda, "Mask DataArray")
    rasters.write(mask_xda, xda_masked, dtype=np.uint8)
    ci.assert_xr_encoding_attrs(xda, mask_xda)

    # Dataset
    xds_masked = get_output(tmp_path, "test_mask_xds.tif", DEBUG)
    mask_xds = rasters.mask(xds, mask)
    assert_chunked_computed(mask_xds, "Mask Dataset")
    rasters.write(mask_xds, xds_masked, dtype=np.uint8)
    ci.assert_xr_encoding_attrs(xds, mask_xds)

    raster_masked_path = rasters_path().joinpath("raster_masked.tif")
    ci.assert_raster_equal(xda_masked, raster_masked_path)
    ci.assert_raster_equal(xds_masked, raster_masked_path)


@s3_env
def test_chunks_paths(tmp_path, raster_path, mask):
    chunked = rasters.mask(raster_path, mask, chunks="auto")
    ci.assert_chunked(chunked)
    chunked_2 = rasters.mask(raster_path, mask, chunks=True)
    ci.assert_chunked(chunked_2)
    computed = rasters.mask(raster_path, mask, chunks=None)
    ci.assert_computed(computed)


@s3_env
@dask_env()
def test_paint(tmp_path, raster_path, mask):
    """Test paint function"""
    # xda, xds
    xda = get_xda(raster_path)
    xds = get_xds(raster_path)

    # -- DataArray --
    # Invert = True
    xda_paint_true = get_output(tmp_path, "test_paint_true_xda.tif", DEBUG)
    paint_true_xda = rasters.paint(
        xda, mask.geometry, value=600, invert=True, **KAPUT_KWARGS
    )
    assert_chunked_computed(paint_true_xda, "Paint DataArray (invert = true)")
    rasters.write(paint_true_xda, xda_paint_true, dtype=np.uint8)
    ci.assert_xr_encoding_attrs(xda, paint_true_xda)

    # Invert = False
    xda_paint_false = get_output(tmp_path, "test_paint_false_xda.tif", DEBUG)
    paint_false_xda = rasters.paint(xda, mask.geometry, value=600, invert=False)
    assert_chunked_computed(paint_false_xda, "Paint DataArray (invert = false)")
    rasters.write(paint_false_xda, xda_paint_false, dtype=np.uint8)
    ci.assert_xr_encoding_attrs(xda, paint_false_xda)

    # -- Dataset --
    # Invert = True
    xds_paint_true = get_output(tmp_path, "test_paint_true_xds.tif", DEBUG)
    paint_true_xds = rasters.paint(xds, mask, value=600, invert=True)
    assert_chunked_computed(paint_true_xds, "Paint Dataset (invert = true)")
    rasters.write(paint_true_xds, xds_paint_true, dtype=np.uint8)
    ci.assert_xr_encoding_attrs(xds, paint_true_xds)

    # Invert = False
    xds_paint_false = get_output(tmp_path, "test_paint_false_xds.tif", DEBUG)
    paint_false_xds = rasters.paint(xds, mask, value=600, invert=False)
    assert_chunked_computed(paint_false_xds, "Paint Dataset (invert = false)")
    rasters.write(paint_false_xds, xds_paint_false, dtype=np.uint8)
    ci.assert_xr_encoding_attrs(xds, paint_false_xds)

    # Check rasters
    raster_paint_true_path = rasters_path().joinpath("paint_true.tif")
    ci.assert_raster_equal(xda_paint_true, raster_paint_true_path)
    ci.assert_raster_equal(xds_paint_true, raster_paint_true_path)

    raster_paint_false_path = rasters_path().joinpath("paint_false.tif")
    ci.assert_raster_equal(xda_paint_false, raster_paint_false_path)
    ci.assert_raster_equal(xds_paint_false, raster_paint_false_path)


@s3_env
@dask_env()
def test_crop(tmp_path, raster_path, mask):
    """Test crop function"""
    # xda, xds
    xda = get_xda(raster_path)
    xds = get_xds(raster_path)

    # DataArray
    xda_cropped = get_output(tmp_path, "test_crop_xda.tif", DEBUG)
    crop_xda = rasters.crop(xda, mask, **KAPUT_KWARGS)
    assert_chunked_computed(crop_xda, "Crop DataArray")
    rasters.write(crop_xda, xda_cropped, dtype=np.uint8)
    ci.assert_xr_encoding_attrs(xda, crop_xda)

    # Dataset
    xds_cropped = get_output(tmp_path, "test_crop_xds.tif", DEBUG)
    crop_xds = rasters.crop(xds, mask)
    assert_chunked_computed(crop_xds, "Crop Dataset")
    rasters.write(crop_xds, xds_cropped, dtype=np.uint8)
    ci.assert_xr_encoding_attrs(xds, crop_xds)

    raster_cropped_xarray_path = rasters_path().joinpath("raster_cropped_xarray.tif")
    ci.assert_raster_equal(xda_cropped, raster_cropped_xarray_path)
    ci.assert_raster_equal(xds_cropped, raster_cropped_xarray_path)

    # Test with mask with Z
    mask_z = geometry.force_3d(mask)
    crop_z = rasters.crop(xda, mask_z)
    assert_chunked_computed(crop_z, "Crop 3D")
    xr.testing.assert_equal(crop_xda, crop_z)
    ci.assert_xr_encoding_attrs(crop_xda, crop_z)


def test_crop_mask_nodata_deprecation(raster_path, mask):
    """The nodata argument of crop and mask is deprecated and ignored"""
    with pytest.deprecated_call():
        rasters.crop(raster_path, mask, nodata=0)
    with pytest.deprecated_call():
        rasters.mask(raster_path, mask, nodata=0)


@s3_env
@is_not_lazy_yet
@dask_env()
def test_sieve(tmp_path, raster_path):
    """Test sieve function"""
    # TODO: not lazy

    # xda
    xda = get_xda(raster_path)

    # Sieve DataArray
    xda_sieved = get_output(tmp_path, "test_sieved_xda.tif", DEBUG)
    sieve_xda = rasters.sieve(xda, sieve_thresh=20, connectivity=4)
    assert_chunked_computed(sieve_xda, "Sieve DataArray")
    rasters.write(sieve_xda, xda_sieved, dtype=np.uint8)
    ci.assert_xr_encoding_attrs(xda, sieve_xda)

    # Test equality
    raster_sieved_path = rasters_path().joinpath("raster_sieved.tif")
    ci.assert_raster_equal(xda_sieved, raster_sieved_path)

    # Sieve From path
    sieve_xda_path = rasters.sieve(raster_path, sieve_thresh=20, connectivity=4)
    assert_chunked_computed(sieve_xda_path, "Sieve DataArray (directly from path)")
    xr.testing.assert_equal(sieve_xda, sieve_xda_path)


@s3_env
@is_not_lazy_yet
@dask_env()
def test_sieve_different_dtypes(tmp_path, raster_path):
    # Test with different dtypes

    # xda
    xda = get_xda(raster_path)

    sieve_xda_float = rasters.sieve(
        xda.astype(np.uint8).astype(np.float32), sieve_thresh=20, connectivity=4
    )
    assert_chunked_computed(sieve_xda_float, "Sieve DataArray (float)")
    sieve_xda_uint = rasters.sieve(
        xda.astype(np.uint8), sieve_thresh=20, connectivity=4
    )
    assert_chunked_computed(sieve_xda_uint, "Sieve DataArray (uint)")
    xr.testing.assert_equal(sieve_xda_uint, sieve_xda_float)


@s3_env
@is_not_lazy_yet
@dask_env()
def test_sieve_dataset(tmp_path, raster_path):
    # xds
    xds = get_xds(raster_path)

    # Dataset
    xds_sieved = get_output(tmp_path, "test_sieved_xds.tif", DEBUG)
    sieve_xds = rasters.sieve(xds, sieve_thresh=20, connectivity=4)
    assert_chunked_computed(sieve_xds, "Sieve Dataset")
    rasters.write(sieve_xds, xds_sieved, dtype=np.uint8)
    ci.assert_xr_encoding_attrs(xds, sieve_xds)

    # Tests
    raster_sieved_path = rasters_path().joinpath("raster_sieved.tif")
    ci.assert_raster_equal(xds_sieved, raster_sieved_path)


@s3_env
@dask_env()
def test_collocate_self(tmp_path, raster_path):
    """Test collocate (with itself) functions"""
    # xda, xds
    xda = get_xda(raster_path)
    xds = get_xds(raster_path)

    # DataArray
    # Check if bad kwargs are ignored
    coll_xda = rasters.collocate(xda, xda, **KAPUT_KWARGS)
    assert_chunked_computed(coll_xda, "Collocate DataArray (self)")
    xr.testing.assert_equal(coll_xda, xda)
    ci.assert_xr_encoding_attrs(xda, coll_xda)

    # Dataset
    coll_xds = rasters.collocate(xds, xds)
    assert_chunked_computed(coll_xds, "Collocate Dataset (self)")
    xr.testing.assert_equal(coll_xds, xds)
    ci.assert_xr_encoding_attrs(xds, coll_xds)

    # Dataset with dataarray
    coll_xds = rasters.collocate(reference=xda, other=xds)
    assert_chunked_computed(coll_xds, "Collocate Dataset with DataArray")
    xr.testing.assert_equal(coll_xds, xds)
    ci.assert_xr_encoding_attrs(xds, coll_xds)


def __test_collocate_output(ref, other, coll, dtype):
    """Test collocated outputs"""
    assert_chunked_computed(coll, f"Collocate DataArray ({dtype})")

    # Keeps the same attrs as the original array (attrs, encoding, dtype and name)
    ci.assert_xr_encoding_attrs(other, coll, unchecked_attr=["grid_mapping"])
    ci.assert_val(coll.dtype, other.dtype, f"Collocated dtype ({dtype})")
    ci.assert_val(coll.name, other.name, f"Collocated name ({float})")

    # But located on the reference one
    assert ref.x.identical(coll.x)
    assert ref.y.identical(coll.y)
    with pytest.raises(AssertionError):
        assert ref.x.identical(other.x), f"Raw x ({dtype})"
    with pytest.raises(AssertionError):
        assert ref.y.identical(other.y), f"Raw y ({dtype})"


@s3_env
@dask_env()
@pytest.mark.parametrize(
    ("ref_type", "other_type"),
    [
        pytest.param("float", "float"),
        # pytest.param("float", "int"),  # GeoUtils doesn't handle int data in reproj
        # pytest.param("int", "int"),  # GeoUtils doesn't handle int data in reproj
        pytest.param("int", "float"),
    ],
)
def test_collocate(tmp_path, ref_type, other_type):
    """Test collocate functions"""

    def __get_read_kw(tp):
        as_type = np.float32 if tp == "float" else np.uint8
        tp_str = "float" if tp == "float" else "uint8"
        return (as_type, tp_str)

    ref_as_type, ref_tp_str = __get_read_kw(ref_type)
    other_as_type, other_tp_str = __get_read_kw(other_type)

    # Inputs
    other = rasters.read(
        rasters_path().joinpath(
            "20191115T233722_S3_SLSTR_RBT_CLOUDS_25000-00m_uint8.tif"
        ),
        as_type=other_as_type,
    )
    ref = rasters.read(
        rasters_path().joinpath("20191115T233722_S3_SLSTR_RBT_HILLSHADE_MERIT_DEM.tif"),
        as_type=other_as_type,
    )

    # Collocate
    # Check if window and bad kwargs are ignored (window can be passed in rst.reproject, which means sth else that rasterio's window)
    coll = rasters.collocate(
        reference=ref, other=other, window=AnyPath("test.geojson"), **KAPUT_KWARGS
    )
    __test_collocate_output(
        ref, other, coll, f"ref: {ref_tp_str} / other: {other_tp_str}"
    )


@s3_env
@dask_env()
def test_collocate_different_crs(tmp_path):
    """Test collocate function (with different CRS)"""
    ref = rasters.read(rasters_path().joinpath("hand_ref.tif"))
    raw = rasters.read(rasters_path().joinpath("hand_raw.tif"))
    ok = rasters_path().joinpath("hand_coll.tif")
    coll = rasters.collocate(reference=ref, other=raw)
    coll_path = get_output(tmp_path, "test_hand_coll.tif", DEBUG)
    rasters.write(coll, coll_path, dtype="float32")
    ci.assert_raster_equal(coll_path, ok)


@s3_env
@pytest.mark.xfail(
    reason="'merge_rasters' is not yet mature in GeoUtils", raises=CPLE_AppDefinedError
)
def test_merge_gtiff(tmp_path, raster_path):
    """Test merge_gtiff function"""
    raster_to_merge_path = rasters_path().joinpath("raster_to_merge.tif")
    raster_merged_gtiff_out = get_output(
        tmp_path, "test_merged.tif", DEBUG, dask_folders=True
    )
    rasters.merge_gtiff(
        [raster_path, raster_to_merge_path],
        raster_merged_gtiff_out,
        merge_algorithm=np.nanmax,
        driver="GTiff",
        dtype="uint8",
    )

    raster_merged_gtiff_path = rasters_path().joinpath("raster_merged.tif")
    ci.assert_raster_equal(raster_merged_gtiff_out, raster_merged_gtiff_path)


@s3_env
@dask_env()
def test_vectorize(tmp_path, raster_path, ds_name):
    """Test vectorize function"""
    # xda, xds
    xda = get_xda(raster_path)
    xds = get_xds(raster_path)

    if shapely.__version__ >= "1.8a1":
        vect_truth_path = rasters_path().joinpath("vector.geojson")
        diss_truth_path = rasters_path().joinpath("dissolved.geojson")
    else:
        print("USING OLD VECTORS")
        vect_truth_path = rasters_path().joinpath("vector_old.geojson")
        diss_truth_path = rasters_path().joinpath("dissolved_old.geojson")

    val = 2
    vect_truth = vectors.read(vect_truth_path)

    # DataArray
    vect_xda = rasters.vectorize(xda)
    vect_val = rasters.vectorize(raster_path, values=val)
    vect_val_diss = rasters.vectorize(raster_path, values=val, dissolve=True)
    vect_val_disc = rasters.vectorize(raster_path, values=[1, 255], keep_values=False)

    import dask

    dask.compute([vect_xda, vect_val_diss, diss_truth_path, vect_val, vect_val_disc])
    ci.assert_geom_equal(vect_xda, vect_truth)
    ci.assert_geom_equal(vect_val_diss, diss_truth_path)
    ci.assert_geom_equal(vect_val, vect_truth.loc[vect_truth.raster_val == val])
    ci.assert_geom_equal(vect_val_disc, vect_truth.loc[vect_truth.raster_val == val])

    # Dataset
    vect_xds = rasters.vectorize(xds)
    ci.assert_geom_equal(vect_xds[ds_name], vect_truth)


@s3_env
@dask_env()
def test_get_valid_vec(tmp_path, raster_path, ds_name):
    """Test get_valid_vector function"""
    # xda, xds
    xda = get_xda(raster_path)
    xds = get_xds(raster_path)

    valid_truth_path = rasters_path().joinpath("valid.geojson")

    # -- Get valid vec
    valid_truth = vectors.read(valid_truth_path)

    # DataArray
    valid_vec = rasters.get_valid_vector(xda)
    ci.assert_geom_equal(valid_vec, valid_truth)

    # Dataset
    valid_vec_xds = rasters.get_valid_vector(xds)
    ci.assert_geom_equal(valid_vec_xds[ds_name], valid_truth)


@s3_env
@pytest.mark.skipif(
    shutil.which("gdalbuildvrt") is None,
    reason="Only works if gdalbuildvrt can be found.",
)
def test_merge_vrt(tmp_path, raster_path):
    """Test merge_vrt function"""
    # SAME CRS
    raster_merged_vrt_path = rasters_path().joinpath("raster_merged.vrt")
    raster_to_merge_path = rasters_path().joinpath("raster_to_merge.tif")
    raster_path = rasters_path().joinpath("raster.tif")

    # Merge VRT
    raster_merged_vrt_out = get_output(tmp_path, "test_merged.vrt", DEBUG)
    rasters.merge_vrt(
        [raster_path, raster_to_merge_path], raster_merged_vrt_out, **KAPUT_KWARGS
    )
    ci.assert_raster_equal(raster_merged_vrt_out, raster_merged_vrt_path)

    os.remove(raster_merged_vrt_out)

    rasters.merge_vrt(
        [raster_path, raster_to_merge_path], raster_merged_vrt_out, abs_path=True
    )
    ci.assert_raster_equal(raster_merged_vrt_out, raster_merged_vrt_path)


@s3_env
@pytest.mark.skipif(
    shutil.which("gdalbuildvrt") is None,
    reason="Only works if gdalbuildvrt can be found.",
)
def test_merge_vrt_different_crs_rel(tmp_path):
    """Test merge_vrt (with different CRS) function"""
    # DIFFERENT CRS
    true_vrt_path = rasters_path().joinpath("merge_32-31.vrt")

    raster_1_path = rasters_path().joinpath(
        "20220228T102849_S2_T31TGN_L2A_134712_RED.tif"
    )
    raster_2_path = rasters_path().joinpath(
        "20220228T102849_S2_T32TLT_L2A_134712_RED.tif"
    )

    # Merge VRT
    raster_merged_vrt_out = get_output(tmp_path, "test_merged.vrt", DEBUG)
    rasters.merge_vrt([raster_1_path, raster_2_path], raster_merged_vrt_out)
    ci.assert_raster_equal(raster_merged_vrt_out, true_vrt_path)


@s3_env
@pytest.mark.skipif(
    shutil.which("gdalbuildvrt") is None,
    reason="Only works if gdalbuildvrt can be found.",
)
def test_merge_vrt_different_crs_abs(tmp_path):
    """Test merge_vrt (with different CRS) function"""
    # DIFFERENT CRS
    true_vrt_path = rasters_path().joinpath("merge_32-31.vrt")

    raster_1_path = rasters_path().joinpath(
        "20220228T102849_S2_T31TGN_L2A_134712_RED.tif"
    )
    raster_2_path = rasters_path().joinpath(
        "20220228T102849_S2_T32TLT_L2A_134712_RED.tif"
    )

    raster_merged_vrt_out = get_output(tmp_path, "test_merged.vrt", DEBUG)
    rasters.merge_vrt(
        [raster_1_path, raster_2_path], raster_merged_vrt_out, abs_path=True
    )
    ci.assert_raster_equal(raster_merged_vrt_out, true_vrt_path)


@s3_env
@pytest.mark.xfail(
    reason="'merge_rasters' is not yet mature in GeoUtils", raises=CPLE_AppDefinedError
)
def test_merge_gtiff_different_crs(tmp_path):
    """Test merge_gtiff (with different CRS) function"""
    # DIFFERENT CRS
    true_tif_path = rasters_path().joinpath("merge_32-31.tif")

    raster_1_path = rasters_path().joinpath(
        "20220228T102849_S2_T31TGN_L2A_134712_RED.tif"
    )
    raster_2_path = rasters_path().joinpath(
        "20220228T102849_S2_T32TLT_L2A_134712_RED.tif"
    )
    # Merge GTiff
    raster_merged_tif_out = get_output(
        tmp_path, "test_merged.tif", DEBUG, dask_folders=True
    )
    rasters.merge_gtiff([raster_1_path, raster_2_path], raster_merged_tif_out)
    ci.assert_raster_max_mismatch(
        raster_merged_tif_out, true_tif_path, max_mismatch_pct=1e-4
    )


def _test_raster_after_write(test_path, dtype, nodata_val):
    with rasterio.open(str(test_path)) as ds:
        assert ds.meta["dtype"] == dtype or ds.meta["dtype"] == dtype.__name__
        assert ds.meta["nodata"] == nodata_val
        assert ds.read()[:, 0, 0] == nodata_val  # Check value

        # Test negative value
        if "uint" not in dtype.__name__:
            assert ds.read()[:, 0, -1] == -3


def test_dim():
    """Test on BEAM-DIMAP function"""
    dim_path = rasters_path().joinpath("DIM.dim")
    dim_img_path = rasters.get_dim_img_path(dim_path)
    assert dim_img_path.is_file(), f"{dim_img_path} is not a file!"
    assert dim_img_path == rasters_path().joinpath("DIM.data", "dim.img")


@s3_env
@dask_env()
@pytest.mark.parametrize(
    ("dtype", "bit_id"),
    [
        pytest.param(np.uint16, 15),
        pytest.param(np.uint8, 7),
        pytest.param(np.uint32, 31),
    ],
)
def test_read_bit_array(dtype, bit_id):
    """Test bit arrays"""
    data = np.ones((1, 2, 2), dtype=dtype)

    # Unpack
    nof_bits = 8 * np.dtype(dtype).itemsize
    bit_arr = rasters.unpackbits(data, nof_bits=nof_bits)
    ci.assert_val(bit_arr.shape, (1, 2, 2, nof_bits), "Bit array shape")

    if os.environ[CI_SERTIT_USE_DASK] == "1":
        # If we want to use dask, convert this array to a dask array
        from dask.array import from_array

        data = from_array(data)

    # Bit
    np_ones = xr.DataArray(data)
    ones = rasters.read_bit_array(np_ones, bit_id=0)
    zeros = rasters.read_bit_array(np_ones, bit_id=list(np.arange(1, bit_id)))

    # Outputs an array (either dask or numpy)
    if os.environ[CI_SERTIT_USE_DASK] == "1":
        import dask

        delayed = []
        delayed.append(
            dask.delayed(np.testing.assert_array_equal)(bit_arr[..., 0], ones)
        )
        delayed.append(dask.delayed(np.testing.assert_array_equal)(np_ones.data, ones))
        for arr in zeros:
            delayed.append(
                dask.delayed(np.testing.assert_array_equal)(np_ones.data, 1 + arr)
            )

        dask.compute(delayed)
    else:
        np.testing.assert_array_equal(np_ones.data, ones)
        for arr in zeros:
            np.testing.assert_array_equal(np_ones.data, 1 + arr)


@s3_env
@dask_env()
@pytest.mark.parametrize(
    ("dtype", "bit_id"),
    [
        pytest.param(np.uint8, 7),
        pytest.param(float, 7),
    ],
)
def test_read_uint8_array(dtype, bit_id):
    # uint8
    data = np.ones((1, 2, 2), dtype=dtype)

    if os.environ[CI_SERTIT_USE_DASK] == "1":
        # If we want to use dask, convert this array to a dask array
        from dask.array import from_array

        data = from_array(data)

    np_ones = xr.DataArray(data)
    ones = rasters.read_uint8_array(np_ones, bit_id=0)
    zeros = rasters.read_uint8_array(np_ones, bit_id=list(np.arange(1, bit_id)))

    # Outputs an array (either dask or numpy)
    if os.environ[CI_SERTIT_USE_DASK] == "1":
        import dask

        delayed = []
        delayed.append(dask.delayed(np.testing.assert_array_equal)(np_ones.data, ones))
        for arr in zeros:
            delayed.append(
                dask.delayed(np.testing.assert_array_equal)(np_ones.data, 1 + arr)
            )

        dask.compute(delayed)
    else:
        np.testing.assert_array_equal(np_ones.data, ones)
        for arr in zeros:
            np.testing.assert_array_equal(np_ones.data, 1 + arr)


@s3_env
@dask_env()
def test_set_nodata():
    """Test xarray functions"""
    nodata_val = 0
    data = [[1, nodata_val, nodata_val], [nodata_val, nodata_val, nodata_val]]
    if os.environ[CI_SERTIT_USE_DASK] == "1":
        # If we want to use dask, convert this array to a dask array
        from dask.array import from_array

        data = from_array(data)

    # Set nodata
    xda = xr.DataArray(
        dims=("x", "y"),
        data=data,
    )
    xda.rio.write_nodata(-9999, inplace=True, encoded=True)
    assert_chunked_computed(xda, "Write nodata (rioxarray)")

    xda_nodata = rasters.set_nodata(xda, nodata_val)
    assert_chunked_computed(xda_nodata, "Set nodata")

    nodata = xr.DataArray(
        dims=("x", "y"), data=[[1, np.nan, np.nan], [np.nan, np.nan, np.nan]]
    )
    xr.testing.assert_equal(xda_nodata, nodata)
    ci.assert_val(xda_nodata.rst.nodata, nodata_val, "Encoded nodata")


@s3_env
@dask_env()
def test_xarray_fct(raster_path):
    """Test xarray functions"""
    xda = get_xda(raster_path)
    xda_sum = xda + xda
    assert_chunked_computed(xda_sum, "Sum between two DataArrays")

    # Mtd
    xda_sum = rasters.set_metadata(xda_sum, xda, "sum")
    assert_chunked_computed(xda_sum, "Set metadata")

    ci.assert_val(xda_sum.rst.crs, xda.rst.crs, "CRS")
    ci.assert_val(xda_sum.rst.nodata, xda.rst.nodata, "nodata")

    ci.assert_val(xda_sum.attrs.pop("long_name"), "sum", "long name")
    ci.assert_val(xda_sum.attrs, xda.attrs, "attributes")
    ci.assert_val(xda_sum.encoding, xda.encoding, "encoding")
    ci.assert_val(xda_sum.rst.transform, xda.rst.transform, "transform")
    ci.assert_val(xda_sum.rst.width, xda.rst.width, "width")
    ci.assert_val(xda_sum.rst.height, xda.rst.height, "height")
    ci.assert_val(xda_sum.rst.count, xda.rst.count, "count")
    ci.assert_val(xda_sum.name, "sum", "name")


@dask_env()
def test_where():
    """Test overloading of xr.where function"""
    new_name = "mask_A"

    data = [[1, 0, 5], [np.nan, 0, 0]]
    if os.environ[CI_SERTIT_USE_DASK] == "1":
        # If we want to use dask, convert this array to a dask array
        from dask.array import from_array

        data = from_array(data)

    xarr = xr.DataArray(dims=("x", "y"), data=data)
    mask_xarr = rasters.where(xarr > 3, 0, 1, xarr, new_name=new_name)
    assert_chunked_computed(mask_xarr, "Where")

    xr.testing.assert_equal(np.isnan(xarr), np.isnan(mask_xarr))

    assert mask_xarr.attrs.pop("long_name") == new_name
    assert xarr.attrs == mask_xarr.attrs
    xr.testing.assert_equal(
        mask_xarr,
        xr.DataArray(
            dims=("x", "y"), data=np.array([[1.0, 1.0, 0.0], [np.nan, 1.0, 1.0]])
        ),
    )


@s3_env
@dask_env()
def test_aspect(tmp_path, dem_path):
    """Test aspect function"""
    aspect_path = rasters_path().joinpath("aspect.tif")

    # Path OUT
    aspect_path_out = get_output(tmp_path, "aspect_out.tif", DEBUG)

    # Aspect
    aspect = rasters.aspect(dem_path)
    assert_chunked_computed(aspect, "Aspect")
    rasters.write(aspect, aspect_path_out, dtype="float32")
    ci.assert_raster_almost_equal(aspect_path, aspect_path_out, decimal=4)


@s3_env
@dask_env()
def test_hillshade(tmp_path, dem_path):
    """Test hillshade function"""
    hlsd_path = rasters_path().joinpath("hillshade.tif")
    hlsd_path_out = get_output(tmp_path, "hillshade_out.tif", DEBUG)

    # Hillshade
    hlsd = rasters.hillshade(dem_path, 34.0, 45.2, surface_fit="ZevenbergThorne")
    assert_chunked_computed(hlsd, "Hillshade")
    rasters.write(hlsd, hlsd_path_out, dtype="float32")
    ci.assert_raster_almost_equal(hlsd_path, hlsd_path_out, decimal=4)


@s3_env
@dask_env()
def test_slope(tmp_path, dem_path):
    """Test slope function"""
    slope_path = rasters_path().joinpath("slope.tif")
    slope_path_out = get_output(tmp_path, "slope_out.tif", DEBUG)
    # Slope
    slp = rasters.slope(dem_path)
    assert_chunked_computed(slp, "Slope")
    rasters.write(slp, slope_path_out, dtype="float32")
    ci.assert_raster_almost_equal(slope_path, slope_path_out, decimal=4)


@s3_env
@dask_env()
def test_slope_rad(tmp_path, dem_path):
    """Test slope (radian) function"""
    slope_r_path = rasters_path().joinpath("slope_r.tif")
    slope_r_path_out = get_output(tmp_path, "slope_r_out.tif", DEBUG)

    # Slope rad
    slp_r = rasters.slope(dem_path, in_pct=False, in_rad=True)
    assert_chunked_computed(slp_r, "Slope (radian)")
    rasters.write(slp_r, slope_r_path_out, dtype="float32")
    ci.assert_raster_almost_equal(slope_r_path, slope_r_path_out, decimal=4)


@s3_env
@dask_env()
def test_slope_pct(tmp_path, dem_path):
    """Test slope (pct) function"""
    slope_p_path = rasters_path().joinpath("slope_p.tif")
    slope_p_path_out = get_output(tmp_path, "slope_p_out.tif", DEBUG)

    # Slope pct
    slp_p = rasters.slope(dem_path, in_pct=True)
    assert_chunked_computed(slp_p, "Slope (%)")
    rasters.write(slp_p, slope_p_path_out, dtype="float32")
    ci.assert_raster_almost_equal(slope_p_path, slope_p_path_out, decimal=4)


@dask_env()
def test_slope_pct_synthetic(tmp_path):
    """Test slope (pct) on a synthetic planar DEM: no external data needed"""
    g = 0.1
    size = 12

    # Planar DEM with a known gradient: z = g * x, metric CRS, 1m pixels
    dem_path = tmp_path / "planar_dem.tif"
    dem = np.tile(np.arange(size, dtype="float32") * g, (size, 1))
    with rasterio.open(
        str(dem_path),
        "w",
        driver="GTiff",
        dtype="float32",
        width=size,
        height=size,
        count=1,
        crs="EPSG:32631",
        transform=rasterio.transform.from_origin(0, size, 1, 1),
    ) as out:
        out.write(dem, 1)

    slp_p = rasters.slope(dem_path, in_pct=True)
    slp_r = rasters.slope(dem_path, in_rad=True)
    assert_chunked_computed(slp_p, "Slope pct (synthetic)")
    assert_chunked_computed(slp_r, "Slope rad (synthetic)")

    def interior_values(xda):
        data = xda.data
        data = data.compute() if hasattr(data, "compute") else np.asarray(data)
        # Interior pixels only: xdem's neighborhood fit makes the 2-px DEM edges NaN
        return data[0, 2:-2, 2:-2]

    pct = interior_values(slp_p)
    rad = interior_values(slp_r)

    # Percent slope of a plane of gradient g is 100 * g (regression: it used to tan the DEM itself)
    np.testing.assert_allclose(pct, 100 * g, rtol=1e-5)
    # Pin from the other side: rad = atan(g) and pct = 100 * tan(rad)
    np.testing.assert_allclose(rad, np.arctan(g), rtol=1e-5)
    np.testing.assert_allclose(pct, 100 * np.tan(rad), rtol=1e-5)


@s3_env
@dask_env()
def test_rasterize_binary(tmp_path, raster_path):
    """Test rasterize fct"""
    xda = get_xda(raster_path)

    # Binary vector
    vec_path = rasters_path().joinpath("vector.geojson")
    raster_true_bin_path = rasters_path().joinpath("rasterized_bin.tif")
    out_bin_path = get_output(tmp_path, "out_bin.tif", DEBUG)

    # Rasterize
    rast_bin = rasters.rasterize(xda, vectors.read(vec_path), **KAPUT_KWARGS)
    assert_chunked_computed(rast_bin, "Rasterize DataArray (binary vector)")
    rasters.write(rast_bin, out_bin_path, dtype=np.uint8, nodata=255)

    ci.assert_raster_almost_equal(raster_true_bin_path, out_bin_path, decimal=4)


@s3_env
@dask_env()
def test_rasterize_float(tmp_path, raster_path):
    # Binary vector with floating point raster
    vec_path = rasters_path().joinpath("vector.geojson")
    raster_float_path = rasters_path().joinpath("raster_float.tif")
    raster_true_bin_path = rasters_path().joinpath("rasterized_bin.tif")
    out_bin_path = get_output(tmp_path, "out_bin_float.tif", DEBUG, dask_folders=True)

    # Rasterize
    rast_bin = rasters.rasterize(rasters.read(raster_float_path), vec_path)
    assert_chunked_computed(
        rast_bin, "Rasterize DataArray (binary vector with floating point raster)"
    )
    rasters.write(rast_bin, out_bin_path, dtype=np.uint8, nodata=255)

    ci.assert_raster_almost_equal(raster_true_bin_path, out_bin_path, decimal=4)


@s3_env
@dask_env()
def test_rasterize_value_field(tmp_path, raster_path):
    # Use value_field
    vec_path = rasters_path().joinpath("vector.geojson")
    raster_true_path = rasters_path().joinpath("rasterized.tif")
    out_path = get_output(tmp_path, "out_rasterized.tif", DEBUG)

    # Rasterize
    rast = rasters.rasterize(
        raster_path, vec_path, value_field="raster_val", dtype=np.uint8
    )
    assert_chunked_computed(rast, "Rasterize DataArray (use value_field)")
    rasters.write(rast, out_path, dtype=np.uint8, nodata=255)

    ci.assert_raster_almost_equal(raster_true_path, out_path, decimal=4)


@s3_env
@dask_env()
def test_rasterize_multi_band_raster(tmp_path, raster_path):
    xda = get_xda(raster_path)
    vec_path = rasters_path().joinpath("vector.geojson")
    raster_true_bin_path = rasters_path().joinpath("rasterized_bin.tif")

    # Multiband raster
    out_bin_mb_path = get_output(tmp_path, "out_bin_mb.tif", DEBUG)

    # Rasterize
    rast_bin = rasters.rasterize(
        xr.concat([xda, xda], dim="band"), vec_path, **KAPUT_KWARGS
    )
    assert_chunked_computed(rast_bin, "Rasterize DataArray (multiband raster)")
    rasters.write(rast_bin, out_bin_mb_path, dtype=np.uint8, nodata=255)

    ci.assert_raster_almost_equal(raster_true_bin_path, out_bin_mb_path, decimal=4)


@s3_env
@dask_env()
def test_get_notata_from_xr(raster_path):
    """Test get_nodata_value_from_xr"""
    ci.assert_val(rasters.read(raster_path).rst.nodata, 255, "nodata")

    raster_path = rasters_path().joinpath(
        "20220228T102849_S2_T31TGN_L2A_134712_RED.tif"
    )
    ci.assert_val(rasters.read(raster_path).rst.nodata, 65535, "nodata")

    raster_path = rasters_path().joinpath(
        "Copernicus_DSM_10_N43_00_W003_00_DEM_resampled.tif"
    )
    ci.assert_val(rasters.read(raster_path).rst.nodata, None, "nodata")

    raster_path = rasters_path().joinpath("dem.tif")
    ci.assert_val(rasters.read(raster_path).rst.nodata, -9999, "nodata")


def test_deg_meters_conversion():
    """
    Test conversions between deg and meters
    https://wiki.openstreetmap.org/wiki/Precision_of_coordinates#Precision_of_latitudes
    """
    # from_deg_to_meters
    ci.assert_val(
        rasters.from_deg_to_meters(1), DEG_LAT_TO_M, "1 degree of latitude in meters"
    )
    ci.assert_val(
        rasters.from_deg_to_meters(1, lat=45),
        78573.71,
        "1 degree of longitude at 45 degrees of latitude in meters",
    )
    ci.assert_val(
        rasters.from_deg_to_meters(1, lat=45, decimals=0),
        78574,
        "1 degree of longitude at 45 degrees of latitude in meters with 0 decimal",
    )
    ci.assert_val(
        rasters.from_deg_to_meters(1, lat=45, decimals=0, average_lat_lon=True),
        round((DEG_LAT_TO_M + 78574) / 2),
        "1 degree of longitude at 45 degrees of latitude in meters (averaged) with 0 decimal",
    )

    # from_deg_to_meters
    ci.assert_val(
        rasters.from_meters_to_deg(0.5), 4.5e-06, "0.5 meter in degrees of latitude"
    )
    ci.assert_val(
        rasters.from_meters_to_deg(0.5, lat=45),
        6.4e-06,
        "0.5 meter in degree of longitude at 45 degrees of latitude",
    )
    ci.assert_val(
        rasters.from_meters_to_deg(0.5, lat=45, decimals=9),
        6.363e-06,
        "0.5 meter in degree of longitude at 45 degrees of latitude with 9 decimal",
    )
    ci.assert_val(
        rasters.from_meters_to_deg(0.5, lat=45, decimals=9, average_lat_lon=True),
        5.432e-06,
        "0.5 meter in degree of longitude at 45 degrees of latitude (averaged) with 9 decimal",
    )


@s3_env
@dask_env()
def test_classify(tmp_path):
    """Test classify"""
    d_ndvi_path = rasters_path() / "20200824_S2_20200908_S2_dNDVI.tif"
    sev_truth = rasters_path() / "fire_sev_ndvi_truth.tif"
    sev_out = get_output(tmp_path, "fire_sev_ndvi.tif", DEBUG, dask_folders=True)

    name = "Classif"
    d_ndvi = rasters.read(d_ndvi_path)
    sev = rasters.classify(d_ndvi, bins=[0.2, 0.55], values=[2, 3, 4], new_name=name)

    ci.assert_val(sev.attrs.pop("long_name"), name, "name")

    assert_chunked_computed(sev, "Classify DataArray")
    rasters.write(sev, sev_out, dtype=np.uint8, nodata=255)
    ci.assert_raster_equal(sev_truth, sev_out)

    with pytest.raises(AssertionError):
        rasters.classify(
            d_ndvi, bins=[0.2, None, 0.55], values=[2, 3, 4, 5], new_name=name
        )


@s3_env
@dask_env()
def test_reproject_rpcs(tmp_path):
    """Test reproject with rpc"""
    spot_path = (
        rasters_path()
        / "IMG_SPOT7_MS_001_A"
        / "DIM_SPOT7_MS_201602150257025_SEN_1671661101.XML"
    )
    copdem_path = rasters_path() / "Copernicus_DSM_10_S07_00_E106_00_DEM.tif"
    rpc_reproj = rasters.reproject(
        spot_path, dem_path=copdem_path, dst_crs="epsg:4326", nodata=0
    )

    ci.assert_val(rpc_reproj.rst.crs.to_epsg(), 4326, "Reprojected CRS")
    ci.assert_val(rpc_reproj.rst.count, 4, "Reprojected count")
    ci.assert_val(rpc_reproj.rst.nodata, 0, "Reprojected nodata")
    assert "x" in rpc_reproj.dims
    assert "y" in rpc_reproj.dims


@s3_env
@dask_env()
def test_reproject_rpcs_no_crs(tmp_path):
    """Test reproject with rpc"""
    spot_path = (
        rasters_path()
        / "0032100150001_01"
        / "SV1-04_20200607_L1B0001022989_0032100150001_01-MUX.tiff"
    )
    copdem_path = rasters_path() / "Copernicus_DSM_10_S07_00_E106_00_DEM.tif"
    arr = rasters.read(spot_path)
    rpc_reproj = rasters.reproject(
        arr, dem_path=copdem_path, dst_crs="epsg:4326", nodata=0
    )

    ci.assert_val(rpc_reproj.rst.crs.to_epsg(), 4326, "Reprojected CRS")
    ci.assert_val(rpc_reproj.rst.count, 4, "Reprojected count")
    ci.assert_val(rpc_reproj.rst.nodata, 0, "Reprojected encoded nodata")
    assert "x" in rpc_reproj.dims
    assert "y" in rpc_reproj.dims


@s3_env
@dask_env()
def test_reproject_gcps(tmp_path):
    """Test reproject with GCPs"""
    spot_path = rasters_path() / "SPOT-5" / "METADATA.DIM"

    with rasterio.open(str(spot_path)) as ds:
        gcps_reproj = rasters.reproject(
            rasters.read(ds.name, indexes=1),
            dst_crs="epsg:4326",
            nodata=0,
        )

        # Update the GCPs and redo a reprojection to see if GCPs are really applied
        updated_gcps = ds.gcps[0]
        # Update height
        for gcp, z in zip(updated_gcps, [226.5, 260, 179, 471.9], strict=True):
            gcp.z = z
        # Update x
        updated_gcps[0].x += 0.3
        updated_gcps[-1].x += 0.3
        updated_raster = rasters.read(ds.name, indexes=1)
        updated_raster.rst.gcps = (updated_gcps, ds.gcps[1])

        updated_gcps_reproj = rasters.reproject(
            updated_raster,
            dst_crs="epsg:4326",
            nodata=0,
        )

    ci.assert_val(gcps_reproj.rst.crs.to_epsg(), 4326, "Reprojected CRS")
    ci.assert_val(gcps_reproj.rst.count, 1, "Reprojected count")
    ci.assert_val(gcps_reproj.rst.nodata, 0, "Reprojected encoded nodata")
    assert "x" in gcps_reproj.dims
    assert "y" in gcps_reproj.dims

    gcps_out = get_output(tmp_path, "gcps.tif", DEBUG, dask_folders=True)
    updated_gcps_out = get_output(
        tmp_path, "updated_gcps.tif", DEBUG, dask_folders=True
    )
    rasters.write(gcps_reproj, gcps_out, dtype=np.uint16, nodata=0)
    rasters.write(updated_gcps_reproj, updated_gcps_out, dtype=np.uint16, nodata=0)
    with pytest.raises(AssertionError):
        ci.assert_raster_equal(gcps_out, updated_gcps_out)


def _write_ortho_reproj(reprojected_xda, ortho_path, **kwargs):
    rasters.write(
        reprojected_xda,
        ortho_path,
        dtype=kwargs.pop("dtype", np.float32),
        nodata=kwargs.pop("nodata", None),
        tags=kwargs.pop("tags", None),
        predictor=kwargs.pop("predictor", None),
        driver=kwargs.pop("driver", None),
        compute=dask.is_chunked(reprojected_xda) ** kwargs,
    )


@s3_env
@dask_env()
def test_reproject(raster_path):
    """Test reproject"""
    # xda
    xda = get_xda(raster_path)

    # -- Reproject to a pixel_size --
    size_arr = rasters.reproject(xda, pixel_size=60)
    ci.assert_val(round(size_arr.rst.res[0]), 60, "Reprojected pixel size")
    ci.assert_val(size_arr.rst.count, 1, "Reprojected count")
    ci.assert_val(size_arr.dims, xda.dims, "Reprojected dimensions")
    with pytest.raises(AssertionError):
        ci.assert_val(round(xda.rst.res[0]), 60, "Native pixel size")

    # -- Reproject to a shape --
    shape_arr = rasters.reproject(xda, shape=(161, 232))
    ci.assert_val(shape_arr.shape, (1, 161, 232), "Reprojected shape")
    ci.assert_val(shape_arr.rio.shape, (161, 232), "Reprojected shape (rio)")
    ci.assert_val(shape_arr.rst.count, 1, "Reprojected count")
    ci.assert_val(shape_arr.dims, xda.dims, "Reprojected dimensions")
    with pytest.raises(AssertionError):
        ci.assert_val(xda.rio.shape, (1, 161, 232), "Native shape")

    # -- Reproject to espg:4326 --
    wgs84_arr = rasters.reproject(xda, dst_crs="EPSG:4326")
    ci.assert_val(wgs84_arr.rst.crs.to_epsg(), 4326, "Reprojected CRS")
    ci.assert_val(wgs84_arr.dims, xda.dims, "Reprojected dimensions")
    with pytest.raises(AssertionError):
        ci.assert_val(xda.rst.crs.to_epsg(), 4326, "Native CRS")

    # -- Reproject to espg:4326 + shape --
    wgs84_arr = rasters.reproject(xda, dst_crs="EPSG:4326", shape=(161, 232))

    # From geographic to projected coordinates
    ci.assert_val(wgs84_arr.dims, xda.dims, "Reprojected dimensions")

    # Tests 4326
    ci.assert_val(wgs84_arr.rst.crs.to_epsg(), 4326, "Reprojected CRS")
    with pytest.raises(AssertionError):
        ci.assert_val(xda.rst.crs.to_epsg(), 4326, "Native CRS")
    ci.assert_val(shape_arr.shape, (1, 161, 232), "Reprojected shape")
    ci.assert_val(shape_arr.rio.shape, (161, 232), "Reprojected shape (rio)")
    ci.assert_val(shape_arr.rst.count, 1, "Reprojected count")
    with pytest.raises(AssertionError):
        ci.assert_val(xda.rst.shape, (1, 161, 232), "Native shape")
