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
"""Script testing the files"""

import logging
import os
import tempfile

import pytest

from ci.script_utils import files_path, get_s3_ci_path, s3_env
from sertit import AnyPath, ci, misc, path

ci.reduce_verbosity()


def test_paths():
    """Test path functions"""
    curr_file = AnyPath(__file__).resolve()
    curr_dir = curr_file.parent
    with misc.chdir(curr_dir):
        # Relative path
        curr_rel_path = path.real_rel_path(curr_file, curr_dir)
        assert curr_rel_path == AnyPath(os.path.join(".", os.path.basename(__file__)))

        # Abspath
        abs_file = path.to_abspath(curr_rel_path)
        assert abs_file == curr_file

        with pytest.raises(FileNotFoundError):
            path.to_abspath("haha.txt", raise_file_not_found=True)

        # with not pytest.raises(FileNotFoundError):
        path.to_abspath("haha.txt", raise_file_not_found=False)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = path.to_abspath(os.path.join(tmp_dir, "haha"))
            assert os.path.isdir(tmp)

        # Listdir abspath
        list_abs = path.listdir_abspath(curr_dir)
        assert curr_file in list_abs

        # Root path
        assert str(abs_file).startswith(str(path.get_root_path()))

        # Writeable
        with tempfile.TemporaryDirectory() as tmp_dir:
            assert path.is_writable(tmp_dir)  # Writeable

        assert not path.is_writable(get_s3_ci_path())  # Not writable
        assert not path.is_writable("cvfgbherth")  # Non-existing


@s3_env
def test_get_file_name():
    """Test get_file_name"""
    file_name = path.get_filename(__file__)
    ci.assert_val(file_name, "test_path", "__file__")
    file_name = path.get_filename(__file__ + "\\")
    ci.assert_val(file_name, "test_path", "__file__ + \\")
    file_name = path.get_filename(__file__ + "/")
    ci.assert_val(file_name, "test_path", "__file__ + /")

    # random
    file = "/test/vector.gpkg"
    ci.assert_val("vector", path.get_filename(file), "gpkg name")
    ci.assert_val(".gpkg", path.get_ext(file, start_with_point=True), "gpkg extension")

    # SAFE (existing)
    fn = (
        files_path()
        / "S2A_MSIL1C_20200824T110631_N0209_R137_T30TTK_20200824T150432.SAFE"
    )
    ci.assert_val(
        path.get_filename(fn),
        "S2A_MSIL1C_20200824T110631_N0209_R137_T30TTK_20200824T150432",
        "SAFE filename (existing)",
    )
    ci.assert_val(
        path.get_ext(fn, start_with_point=True),
        ".SAFE",
        "SAFE dir extension (existing)",
    )

    # SAFE (non-existing)
    fn = "/test/S2A_MSIL1C_20200824T110631_N0209_R137_T30TTK_20200824T150432.SAFE"
    ci.assert_val(
        path.get_filename(fn),
        "S2A_MSIL1C_20200824T110631_N0209_R137_T30TTK_20200824T150432",
        "SAFE filename (non-existing)",
    )
    ci.assert_val(
        path.get_ext(fn, start_with_point=True),
        ".SAFE",
        "SAFE dir extension  (non-existing)",
    )

    # tar gz
    file = "/fkjzeh-r_éfertg.tar.gz"
    ci.assert_val("fkjzeh-r_éfertg", path.get_filename(file), "tar.gz name")
    ci.assert_val(
        ".tar.gz", path.get_ext(file, start_with_point=True), "tar.gz extension"
    )

    # Multi point files
    fn = "/test/HLS.L30.T42RVR.2022240T055634.v2.0.B01.tif"
    ci.assert_val(
        path.get_filename(fn),
        "HLS.L30.T42RVR.2022240T055634.v2.0.B01",
        "Multi-point file name",
    )
    ci.assert_val(
        path.get_ext(fn, start_with_point=True), ".tif", "Multi-point file extension"
    )

    # Multi point directory (existing)
    fn = files_path() / "HLS.L30.T42RVR.2022240T055634.v2.0"
    ci.assert_val(
        path.get_filename(fn),
        "HLS.L30.T42RVR.2022240T055634.v2.0",
        "Multi-point directory name (existing)",
    )
    ci.assert_val(
        path.get_ext(fn, start_with_point=True),
        "",
        "Multi-point folder extension (existing)",
    )

    # Multi point directory (non-existing) -> faulty behaviour...
    fn = files_path() / "HLS.L30.T42RVR.2022240T055634.v2.1"
    ci.assert_val(
        path.get_filename(fn),
        "HLS.L30.T42RVR.2022240T055634.v2",
        "Multi-point directory name (non-existing)",
    )
    ci.assert_val(
        path.get_ext(fn, start_with_point=True),
        ".1",
        "Multi-point folder extension (non-existing)",
    )

    # Chained extensions
    fn = "/test/S3B_SL_1_RBT____20200909T104016_0179_043_165_2340_LN2_O_NT_004.SEN3.zip"
    ci.assert_val(
        path.get_filename(fn),
        "S3B_SL_1_RBT____20200909T104016_0179_043_165_2340_LN2_O_NT_004",
        "Chained extensions (.SEN3.zip) filename",
    )
    ci.assert_val(
        path.get_ext(fn, start_with_point=True),
        ".zip",
        "Chained extensions (.SEN3.zip) extension",
    )

    fn = r"/test/S2A_MSIL1C_20200824T110631_N0209_R137_T30TTK_20200824T150432.SAFE.zip"
    ci.assert_val(
        path.get_filename(fn),
        "S2A_MSIL1C_20200824T110631_N0209_R137_T30TTK_20200824T150432",
        "Chained extensions (.SAFE.zip) filename",
    )
    ci.assert_val(
        path.get_ext(fn, start_with_point=True),
        ".zip",
        "Chained extensions (.SAFE.zip) extension",
    )

    fn = r"/test/S2A_MSIL1C_20200824T110631_N0209_R137_T30TTK_20200824T150432.SAFE.tar.gz.zip"
    file_name = path.get_filename(fn, other_exts=".gz.zip")
    ci.assert_val(
        file_name,
        "S2A_MSIL1C_20200824T110631_N0209_R137_T30TTK_20200824T150432",
        "Chained extensions (made-up ext) filename",
    )
    ci.assert_val(
        path.get_ext(fn, start_with_point=True),
        ".zip",
        "Chained extensions (made-up ext) extension",
    )


def test_find_files():
    """Test find_files"""
    names = os.path.basename(__file__)
    root_paths = AnyPath(__file__).parent
    max_nof_files = 1
    get_as_str = True

    # Test
    found_path = path.find_files(names, root_paths, max_nof_files, get_as_str)

    assert found_path == AnyPath(__file__)

    with pytest.raises(FileNotFoundError):
        path.find_files("cefv", root_paths, max_nof_files, get_as_str)

    with pytest.raises(FileNotFoundError):
        path.find_files(names, "frz", max_nof_files, get_as_str)


def test_get_file_in_dir():
    """Test get_file_in_dir"""
    # Get parent dir
    folder = os.path.dirname(os.path.realpath(__file__))

    # Test
    file = path.get_file_in_dir(
        folder, "path", ".py", filename_only=False, get_list=True, exact_name=False
    )
    filename = path.get_file_in_dir(
        folder,
        path.get_filename(__file__),
        "py",
        filename_only=True,
        get_list=False,
        exact_name=True,
    )

    assert file[0] == AnyPath(__file__)
    assert filename == os.path.basename(__file__)

    files = path.get_file_in_dir(
        folder, "*", ".py", filename_only=False, get_list=True, exact_name=False
    )
    assert len(files) > 1

    first_file = path.get_file_in_dir(
        folder, "*", ".py", filename_only=False, get_list=False, exact_name=False
    )
    ci.assert_val(files[0], first_file, "First file")

    with pytest.raises(FileNotFoundError):
        path.get_file_in_dir(
            "fergerg",
            path.get_filename(__file__),
            "py",
            filename_only=True,
            get_list=False,
            exact_name=True,
        )

    with pytest.raises(FileNotFoundError):
        path.get_file_in_dir(
            folder,
            "srger",
            "py",
            filename_only=True,
            get_list=False,
            exact_name=True,
        )


def test_cloud_path(tmp_path, caplog):
    """Test cloud path"""
    ci.assert_val(path.is_cloud_path(tmp_path), False, "Local dir")
    ci.assert_val(path.is_path(AnyPath(str(tmp_path / "x.tif"))), True, "Local UPath")
    ci.assert_val(path.is_cloud_path("s3://test"), True, "Cloud dir")
    ci.assert_val(path.is_cloud_path(1), False, "Not a path")

    # Cloud path given as str warns to prefer a UPath, everything else is silent
    with caplog.at_level(logging.WARNING):
        path.warn_cloud_path_as_str("s3://test")
        assert "Cloud path given as str" in caplog.text
        caplog.clear()
        path.warn_cloud_path_as_str(AnyPath("s3://test"))
        path.warn_cloud_path_as_str(tmp_path)
        path.warn_cloud_path_as_str(1)
        assert "Cloud path given as str" not in caplog.text


def test_cloudpathlib_compat():
    """cloudpathlib paths are accepted with a deprecation warning (sertit 1.x compatibility)"""
    cloudpathlib = pytest.importorskip("cloudpathlib")
    from cloudpathlib.exceptions import AnyPathTypeError

    cp_path = cloudpathlib.AnyPath("s3://bucket/key.tif")

    with pytest.warns(DeprecationWarning):
        converted = AnyPath(cp_path)
    assert str(converted) == "s3://bucket/key.tif"

    with pytest.warns(DeprecationWarning):
        assert path.is_path(cp_path)
    with pytest.warns(DeprecationWarning):
        assert path.is_cloud_path(cp_path)

    # Invalid inputs raise cloudpathlib's AnyPathTypeError when it is installed
    with pytest.raises(AnyPathTypeError):
        AnyPath(42)


def test_any_path_passthrough_and_fallback(tmp_path, monkeypatch):
    """UPath/pathlib inputs pass through silently; without cloudpathlib, TypeError stays plain"""
    import warnings

    from upath import UPath

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning would fail the passthrough
        u = AnyPath(UPath(str(tmp_path)))
        assert isinstance(u, UPath) and str(u) == str(tmp_path)
        p = AnyPath(tmp_path)  # pathlib.Path input
        assert isinstance(p, UPath) and str(p) == str(tmp_path)

    # Simulate a base install without cloudpathlib: invalid input keeps the plain TypeError
    monkeypatch.setattr("sertit.cloudpathlib", None)
    with pytest.raises(TypeError) as excinfo:
        AnyPath(42)
    assert type(excinfo.value) is TypeError


def test_anypath_legacy_s3_endpoint_warning(monkeypatch):
    """Bare s3:// paths warn when AWS_S3_ENDPOINT is set without AWS_ENDPOINT_URL"""
    import warnings

    monkeypatch.setenv("AWS_S3_ENDPOINT", "https://s3.example.com")
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)

    with pytest.warns(UserWarning, match="AWS_S3_ENDPOINT"):
        AnyPath("s3://bucket/key.tif")

    # Standard variable set: botocore's chain resolves the endpoint, no warning
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://s3.example.com")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        AnyPath("s3://bucket/key.tif")
    assert not [w for w in caught if "AWS_S3_ENDPOINT" in str(w.message)]

    # Explicit endpoint_url: no warning
    monkeypatch.delenv("AWS_ENDPOINT_URL")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        AnyPath("s3://bucket/key.tif", endpoint_url="https://s3.example.com")
    assert not [w for w in caught if "AWS_S3_ENDPOINT" in str(w.message)]

    # Legacy variable unset: no warning
    monkeypatch.delenv("AWS_S3_ENDPOINT")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        AnyPath("s3://bucket/key.tif")
    assert not [w for w in caught if "AWS_S3_ENDPOINT" in str(w.message)]
