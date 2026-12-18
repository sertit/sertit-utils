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
"""Script testing the CI"""

import contextlib
import os
import tempfile

import pytest
import rasterio
from tempenv import tempenv
from upath import UPath as AnyPath

from ci.script_utils import CI_SERTIT_S3
from sertit import ci, misc, rasters, s3
from sertit.ci import AWS_ACCESS_KEY_ID, AWS_S3_ENDPOINT, AWS_SECRET_ACCESS_KEY
from sertit.unistra import (
    _get_db_path,
    define_s3_client,
    get_db2_path,
    get_db3_path,
    get_geodatastore,
    s3_env,
    s3_storage_options,
    unistra_s3,
)

ci.reduce_verbosity()


def base_fct():
    raster_path = AnyPath(
        "s3://sertit-ci/sertit_utils",
        **s3.s3_storage_options(endpoint="s3.unistra.fr"),
    ).joinpath("DATA", "rasters", "raster.tif")
    assert raster_path.fs.endpoint_url == "https://s3.unistra.fr"
    assert raster_path.is_file()
    assert rasters.read(raster_path).rio.count == 1


@s3_env
def test_with_s3():
    base_fct()


def test_without_s3():
    # Unconfigured cloud paths carry no options: they don't reach sertit's endpoint
    with pytest.raises(AssertionError):
        raster_path = AnyPath("s3://sertit-ci/sertit_utils").joinpath(
            "DATA", "rasters", "raster.tif"
        )
        assert raster_path.fs.endpoint_url == "https://s3.unistra.fr"


def core_fct():
    with tempenv.TemporaryEnvironment(
        {s3.USE_S3_STORAGE: "1", AWS_S3_ENDPOINT: None, CI_SERTIT_S3: "1"}
    ):
        # Test s3_env and its internal S3 filesystem setup (called inside)
        raster_path = AnyPath(
            "s3://sertit-ci/sertit_utils",
            **s3.s3_storage_options(endpoint="s3.unistra.fr"),
        ).joinpath("DATA", "rasters", "raster.tif")
        assert raster_path.fs.endpoint_url == "https://s3.unistra.fr"
        assert raster_path.is_file()
        assert rasterio.open(str(raster_path)).count == 1
        assert rasters.read(raster_path).rio.count == 1

    # Test profile
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
        credentials = (
            f"[unistra]\n"
            f"aws_access_key_id={os.getenv(AWS_ACCESS_KEY_ID)}\n"
            f"aws_secret_access_key={os.getenv(AWS_SECRET_ACCESS_KEY)}\n"
        )
        f.write(credentials)
        filename = f.name
    with tempenv.TemporaryEnvironment(
        {
            s3.USE_S3_STORAGE: "1",
            AWS_ACCESS_KEY_ID: None,
            AWS_SECRET_ACCESS_KEY: None,
            AWS_S3_ENDPOINT: None,
            "AWS_SHARED_CREDENTIALS_FILE": filename,
            CI_SERTIT_S3: "1",
        }
    ):
        # Test s3_env and its internal S3 filesystem setup (called inside)
        raster_path = AnyPath(
            "s3://sertit-ci/sertit_utils",
            **s3.s3_storage_options(endpoint="s3.unistra.fr", profile_name="unistra"),
        ).joinpath("DATA", "rasters", "raster.tif")
        assert raster_path.fs.endpoint_url == "https://s3.unistra.fr"
        assert raster_path.is_file()
        assert rasterio.open(str(raster_path)).count == 1
        assert rasters.read(raster_path).rio.count == 1

    with tempenv.TemporaryEnvironment(
        {
            s3.USE_S3_STORAGE: "1",
            AWS_ACCESS_KEY_ID: None,
            AWS_SECRET_ACCESS_KEY: None,
            AWS_S3_ENDPOINT: None,
            "AWS_SHARED_CREDENTIALS_FILE": filename,
            CI_SERTIT_S3: "1",
        }
    ):
        # Test s3_storage_options: the "unistra" profile is picked up automatically
        raster_path = AnyPath(
            "s3://sertit-ci/sertit_utils",
            **s3_storage_options(),
        ).joinpath("DATA", "rasters", "raster.tif")
        assert raster_path.fs.endpoint_url == "https://s3.unistra.fr"
        assert raster_path.is_file()
        assert rasterio.open(str(raster_path)).count == 1
        assert rasters.read(raster_path).rio.count == 1

    # Test get_geodatastore without s3
    try:
        with tempenv.TemporaryEnvironment({s3.USE_S3_STORAGE: "0"}):
            assert str(get_geodatastore()).endswith("BASES_DE_DONNEES")
    except NotADirectoryError:
        import sys

        if sys.platform == "win32":
            import pytest

            pytest.xfail(
                reason="'geodatastore' is only accessible trough s3 on Windows."
            )


@s3_env
def test_unistra_s3_decorator():
    core_fct()


def test_unistra_s3_context_manager():
    with unistra_s3():
        core_fct()


@pytest.mark.skipif(not misc.in_docker(), reason="Only works in docker")
def test_mnt():
    """Test mounted directories"""
    with contextlib.suppress(NotADirectoryError):
        assert get_db2_path() == "/mnt/ds2_db2"

    with contextlib.suppress(NotADirectoryError):
        assert get_db3_path() == "/mnt/ds2_db3"

    with pytest.raises(NotADirectoryError):
        _get_db_path(5)


def test_define_s3_client_deprecated():
    """define_s3_client is a deprecated no-op kept for sertit 1.x compatibility"""
    with pytest.warns(DeprecationWarning):
        assert define_s3_client() is None


def test_unistra_s3_storage_options_kwargs():
    """Endpoint and profile given by the caller override the Unistra defaults"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        credentials_file = os.path.join(tmp_dir, "credentials")
        with open(credentials_file, "w") as f:
            f.write("[unistra]\naws_access_key_id=k\naws_secret_access_key=s\n")
        with tempenv.TemporaryEnvironment(
            {
                "AWS_SHARED_CREDENTIALS_FILE": credentials_file,
                AWS_S3_ENDPOINT: None,
                "AWS_ENDPOINT_URL": None,
                "AWS_S3_PROFILE": None,
                AWS_ACCESS_KEY_ID: None,
                AWS_SECRET_ACCESS_KEY: None,
            }
        ):
            # Unistra's endpoint and auto-detected profile by default
            opts = s3_storage_options()
            assert opts["endpoint_url"] == "https://s3.unistra.fr"
            assert opts["profile"] == "unistra"

            # The documented kwargs are accepted and override the defaults
            opts = s3_storage_options(endpoint="other.example.org")
            assert opts["endpoint_url"] == "https://other.example.org"

            opts = s3_storage_options(profile_name="custom")
            assert opts["profile"] == "custom"
