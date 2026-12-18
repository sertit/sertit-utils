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
"""Script testing SNAP functions"""

import numpy as np
import pytest
import xarray as xr

from ci.script_utils import dask_env, display_path, s3_env
from sertit import ci, display, rasters

ci.reduce_verbosity()


@s3_env
@dask_env()
def test_display():
    """Testing Display functions"""
    path_2d = display_path().joinpath("2d.tif")
    path_3d = display_path().joinpath("3d.tif")
    path_3d_minmax = display_path().joinpath("3d_minmax.tif")
    path_stack = display_path().joinpath("stack.tif")

    # Open data (xarray DataArrays, masked positions as NaNs)
    arr_2d = rasters.read(path_2d)
    arr_3d = rasters.read(path_3d)
    arr_3d_m = rasters.read(path_3d_minmax)
    stack = rasters.read(path_stack)

    # Scale data (the stack is a DataArray: this exercises the xarray path)
    scaled_2d = display.scale(stack[0, ...])
    scaled_3d = display.scale(stack)
    scaled_3d_m = display.scale(stack, perc=0)

    # Test: both paths compute in float32, but the quantile computation order
    # can still shift a pixel by up to 1 float32 ulp (5.96e-08 measured here,
    # on the 3D stack): the float comparisons use assert_allclose with the
    # tolerance assert_almost_equal(decimal=7) gave (absolute 1.5e-7), the uint8
    # ones stay exact
    xr.testing.assert_allclose(scaled_2d, arr_2d[0, ...], rtol=0, atol=1.5e-7)
    xr.testing.assert_allclose(scaled_3d, arr_3d, rtol=0, atol=1.5e-7)
    xr.testing.assert_allclose(scaled_3d_m, arr_3d_m, rtol=0, atol=1.5e-7)

    # Scale to uint8
    scaled_uint8_2d = display.scale_to_uint8(stack[0, ...])
    scaled_uint8_3d = display.scale_to_uint8(stack)

    assert scaled_uint8_2d.dtype == scaled_uint8_3d.dtype == np.uint8
    xr.testing.assert_equal(
        scaled_uint8_2d, (arr_2d[0, ...] * 254 + 1).astype(np.uint8)
    )
    xr.testing.assert_equal(scaled_uint8_3d, (arr_3d * 254 + 1).astype(np.uint8))

    with pytest.raises(ValueError):
        display.scale(np.expand_dims(stack.values, 0))


# Synthetic tests below, they need no external data


def test_display_scale_numpy():
    """Scaling numpy arrays: 2D/3D arrays with NaN and masked positions"""
    # 2D with one NaN: ignored in the percentiles (the stretch starts exactly
    # at the next pixel), kept as NaN in the output
    arr = np.arange(100, dtype=np.float32).reshape(10, 10)
    arr[0, 0] = np.nan
    scaled = display.scale(arr, perc=0)
    assert scaled.dtype == np.float32
    assert np.isnan(scaled[0, 0])
    assert float(scaled[0, 1]) == 0.0  # the NaN (the min value) is excluded
    assert float(np.nanmin(scaled)) == 0.0
    assert float(np.nanmax(scaled)) == 1.0

    # 3D band-first (rasterio convention): each band is scaled independently
    arr3d = np.arange(300, dtype=np.float32).reshape(3, 10, 10)
    arr3d[1, 5, 5] = np.nan
    scaled3d = display.scale(arr3d, perc=0)
    assert scaled3d.dtype == np.float32
    for band in range(3):
        assert float(np.nanmin(scaled3d[band])) == 0.0
        assert float(np.nanmax(scaled3d[band])) == 1.0
    assert np.isnan(scaled3d[1, 5, 5])

    # Masked arrays: masked positions handled as NaNs, a plain ndarray comes
    # back (the masked value 0 is excluded from the percentiles, which start
    # at the next pixel)
    data = np.arange(100, dtype=np.float32).reshape(10, 10)
    mask = np.zeros((10, 10), dtype=bool)
    mask[0, 0] = True
    masked = np.ma.masked_array(data, mask=mask)
    scaled_m = display.scale(masked, perc=0)
    assert type(scaled_m) is np.ndarray
    assert scaled_m.dtype == np.float32
    assert np.isnan(scaled_m[0, 0])
    assert float(scaled_m[0, 1]) == 0.0  # the masked value is excluded
    assert float(np.nanmin(scaled_m)) == 0.0
    assert float(np.nanmax(scaled_m)) == 1.0

    # uint8 on the same inputs: masked/NaN positions fall back to 0 (the
    # nodata value), the valid pixels span 1 to 255
    for source in (arr, arr3d, masked):
        uint8 = display.scale_to_uint8(source, perc=0)
        assert uint8.dtype == np.uint8
        assert int(uint8.min()) == 0
        assert int(uint8.max()) == 255
        assert int(uint8[uint8 > 0].min()) == 1


def test_display_scale_stretch():
    """stretch_min/stretch_max cut the given percentiles, on both paths"""
    # 8x8 array (below the DataArray subsampling threshold): the 5th and 95th
    # percentiles (3.15 and 59.85) fall between pixels, no boundary ambiguity
    arr = np.arange(64, dtype=np.float32).reshape(8, 8)
    da = xr.DataArray(arr, dims=("y", "x"))

    # Distinct stretch values: below the p5 and above the p95, the values are
    # clipped (0 to 3 and 60 to 63), the 56 others are stretched in between
    for values in (
        display.scale(arr, stretch_min=5, stretch_max=95),
        display.scale(da, stretch_min=5, stretch_max=95).values,
    ):
        assert np.count_nonzero(values == 0) == 4
        assert np.count_nonzero(values == 1) == 4
        assert np.count_nonzero((values > 0) & (values < 1)) == 56

    # A single stretch value is mirrored symmetrically: (20, 80) cuts the
    # 20th/80th percentiles (12.6 and 50.4)
    np.testing.assert_array_equal(
        display.scale(arr, stretch_min=20), display.scale(arr, stretch_max=80)
    )

    # A stretch takes precedence over perc
    np.testing.assert_array_equal(
        display.scale(arr, perc=0, stretch_min=20), display.scale(arr, stretch_min=20)
    )

    # Out-of-range and non-increasing stretch values are rejected
    with pytest.raises(ValueError, match="between 0 and 100"):
        display.scale(arr, stretch_min=150)
    with pytest.raises(ValueError, match="increasing"):
        display.scale(arr, stretch_min=60)  # mirrored: (60, 40)


def test_display_scale_xarray_dask():
    """A dask-backed DataArray stays dask-backed after scaling"""
    dsa = pytest.importorskip("dask.array")

    data = dsa.from_array(
        np.arange(2_000, dtype=np.float32).reshape(20, 100), chunks=(10, 50)
    )
    da = xr.DataArray(data, dims=("y", "x"))

    scaled = display.scale(da, perc=0)
    # Still lazy: not computed
    assert isinstance(scaled.data, dsa.Array)
    # Computing it yields finite values in [0, 1], in float32
    computed = scaled.compute()
    assert computed.dtype == np.float32
    assert np.isfinite(computed.values).all()
    assert float(computed.min()) == 0.0
    assert float(computed.max()) == 1.0
