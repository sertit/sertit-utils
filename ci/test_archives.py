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
"""Script testing the archives"""

import os
import shutil
from uuid import uuid4

import pytest
from lxml import etree, html

from ci.script_utils import LANDSAT_NAME, files_path, s3_env
from sertit import archives, ci, files, path, s3, vectors

ci.reduce_verbosity()


@s3_env
def test_archive(tmp_path):
    """Test extracting functions"""
    # Archives
    zip_file = files_path().joinpath("test_zip.zip")
    zip2_file = files_path().joinpath("test_zip.zip")  # For overwrite
    zip_without_directory = files_path().joinpath("test_zip_without_directory.zip")
    tar_file = files_path().joinpath("test_tar.tar")
    tar_gz_file = files_path().joinpath("test_targz.tar.gz")

    # Core dir
    core_dir = files_path().joinpath("core")
    folder = core_dir
    archives_list = [
        zip_file,
        tar_file,
        tar_gz_file,
        folder,
        zip2_file,
        zip_without_directory,
    ]

    # Extract
    extracted_dirs = archives.extract_files(archives_list, tmp_path, overwrite=True)
    archives.extract_files([zip2_file], tmp_path, overwrite=False)  # Already existing

    # Test
    for ex_dir in extracted_dirs:
        ci.assert_dir_equal(core_dir, ex_dir)

    # Archive
    archive_base = os.path.join(tmp_path, "archive")
    for fmt in ["zip", "tar", "gztar"]:
        archive_fn = archives.archive(
            folder_path=core_dir, archive_path=archive_base, fmt=fmt
        )
        out = archives.extract_file(archive_fn, tmp_path)
        # an additional folder is created
        out_dir = path.listdir_abspath(out)[0]
        ci.assert_dir_equal(core_dir, out_dir)

        # Remove out directory in order to avoid any interferences
        files.remove(out)

    # Add to zip
    core_copy = files.copy(core_dir, os.path.join(tmp_path, "core2"))
    scratch = None
    if path.is_cloud_path(zip2_file):
        # add_to_zip updates the zip in place on the cloud: work on a scratch copy, not on the fixture
        scratch = files_path() / f"test_add_to_zip_{uuid4().hex[:8]}"
        scratch_zip = scratch / "test_zip.zip"
        scratch_zip.fs.put_file(str(files.copy(zip2_file, tmp_path)), str(scratch_zip))
        zip_in = scratch_zip
    else:
        zip_in = archive_base + ".zip"

    try:
        zip_out = archives.add_to_zip(zip_in, core_copy)
        ci.assert_val(str(zip_out), str(zip_in), "add_to_zip returns the updated zip")

        # Non existing
        with pytest.raises(FileNotFoundError):
            archives.add_to_zip("not_existing.zip", core_copy)

        # Extract
        unzip_out = os.path.join(tmp_path, "out")
        unzip_out = archives.extract_file(zip_out, unzip_out)

        # Test
        unzip_dirs = path.listdir_abspath(unzip_out)

        assert len(unzip_dirs) == 2
        ci.assert_dir_equal(unzip_dirs[0], unzip_dirs[1])
    finally:
        if scratch is not None and scratch.exists():
            scratch.fs.rm(str(scratch), recursive=True)


@s3_env
def test_archive_cloud(tmp_path, landsat_prod):
    arch_path = archives.archive(landsat_prod, tmp_path / LANDSAT_NAME)
    ci.assert_val(arch_path.name, LANDSAT_NAME + ".zip", "archive name")


def test_archived_err(tmp_path):
    txt_path = tmp_path / "hello.txt"
    txt_path.write_text("test")

    with pytest.raises(TypeError):
        archives.extract_file(txt_path, tmp_path)


@s3_env
def test_archived_path(landsat_prod, landsat_zip, landsat_tar):
    # Archive file
    tif_name = "LM05_L1TP_200030_20121230_20200820_02_T2_QA_RADSAT.TIF"
    tif_ok = f"{landsat_prod.name}/{tif_name}"
    tif_regex = f".*{tif_name}"
    assert tif_ok == archives.get_archived_path(landsat_zip, tif_regex)
    assert tif_ok == archives.get_archived_path(landsat_zip, tif_regex, as_list=True)[0]
    assert tif_ok == archives.get_archived_path(landsat_tar, ".*RADSAT")


@s3_env
def test_archived_rio_path(landsat_prod, landsat_zip, landsat_tar):
    # Archive file
    tif_name = "LM05_L1TP_200030_20121230_20200820_02_T2_QA_RADSAT.TIF"
    tif_regex = f".*{tif_name}"

    # RASTERIO
    tif_zip = archives.get_archived_rio_path(landsat_zip, tif_regex)
    tif_list = archives.get_archived_rio_path(landsat_zip, tif_regex, as_list=True)
    tif_tar = archives.get_archived_rio_path(landsat_tar, ".*RADSAT")
    tif_ok = landsat_prod.joinpath(tif_name)
    ci.assert_raster_equal(tif_ok, tif_zip)
    ci.assert_raster_equal(tif_ok, tif_list[0])
    ci.assert_raster_equal(tif_ok, tif_tar)

    file_list = archives.get_archived_file_list(landsat_zip)
    ci.assert_raster_equal(
        tif_ok,
        archives.get_archived_rio_path(landsat_zip, tif_regex, file_list=file_list),
    )


@s3_env
def test_archived_rio_path_safe(tmp_path, landsat_prod, landsat_zip):
    # SAFE.zip
    safe_zip_file = files.copy(landsat_zip, tmp_path / f"{LANDSAT_NAME}.SAFE.zip")
    ci.assert_val(
        safe_zip_file.name, f"{LANDSAT_NAME}.SAFE.zip", "archive name"
    )  # Just to be sure

    # Archive file
    tif_name = "LM05_L1TP_200030_20121230_20200820_02_T2_QA_RADSAT.TIF"
    tif_ok = landsat_prod.joinpath(tif_name)
    tif_regex = f".*{tif_name}"

    rio_safe_zip = archives.get_archived_rio_path(safe_zip_file, tif_regex)
    ci.assert_raster_equal(tif_ok, rio_safe_zip)


@s3_env
def test_archived_vectors(tmp_path, landsat_prod, landsat_zip, landsat_tar):
    # VECTORS
    vect_name = "map-overlay.kml"
    vec_ok_path = landsat_prod.joinpath(vect_name)
    if shutil.which("ogr2ogr"):  # Only works if ogr2ogr can be found.
        vect_regex = f".*{vect_name}"
        vect_zip = vectors.read(landsat_zip, archive_regex=vect_regex)
        vect_tar = vectors.read(landsat_tar, archive_regex=r".*overlay\.kml")
        vect_ok = vectors.read(vec_ok_path)
        assert not vect_ok.empty
        ci.assert_geom_equal(vect_ok, vect_zip)
        ci.assert_geom_equal(vect_ok, vect_tar)


@s3_env
def test_archived_xml(tmp_path, landsat_prod, landsat_zip, landsat_tar):
    # XML
    xml_name = "LM05_L1TP_200030_20121230_20200820_02_T2_MTL.xml"
    xml_ok_path = landsat_prod.joinpath(xml_name)
    if path.is_cloud_path(files_path()):
        xml_ok_path = str(s3.download(xml_ok_path, tmp_path / xml_ok_path.name))
    else:
        xml_ok_path = str(xml_ok_path)

    xml_regex = f".*{xml_name}"
    xml_zip = archives.read_archived_xml(landsat_zip, xml_regex)
    xml_tar = archives.read_archived_xml(landsat_tar, r".*_MTL\.xml")
    xml_ok = etree.parse(xml_ok_path).getroot()
    ci.assert_xml_equal(xml_ok, xml_zip)
    ci.assert_xml_equal(xml_ok, xml_tar)

    # SAFE.zip
    safe_zip_name = f"{LANDSAT_NAME}.SAFE.zip"
    safe_zip_file = files.copy(landsat_zip, tmp_path / safe_zip_name)
    ci.assert_val(safe_zip_file.name, safe_zip_name, "archive name")  # Just to be sure

    xml_safe_zip = archives.read_archived_xml(safe_zip_file, xml_regex)
    ci.assert_xml_equal(xml_ok, xml_safe_zip)


@s3_env
def test_archived_html(tmp_path):
    # FILE + HTML
    html_zip_file = files_path().joinpath("productPreview.zip")
    html_tar_file = files_path().joinpath("productPreview.tar")
    html_name = "productPreview.html"
    html_ok_path = files_path().joinpath(html_name)
    if path.is_cloud_path(files_path()):
        html_ok_path = str(s3.download(html_ok_path, tmp_path / html_ok_path.name))
    else:
        html_ok_path = str(html_ok_path)

    html_regex = f".*{html_name}"

    # FILE
    file_zip = archives.read_archived_file(html_zip_file, html_regex)
    file_tar = archives.read_archived_file(html_tar_file, html_regex)
    html_ok = html.parse(html_ok_path).getroot()
    ci.assert_html_equal(html_ok, html.fromstring(file_zip))
    ci.assert_html_equal(html_ok, html.fromstring(file_tar))

    file_list = archives.get_archived_file_list(html_zip_file)
    ci.assert_html_equal(
        html_ok,
        html.fromstring(
            archives.read_archived_file(html_zip_file, html_regex, file_list=file_list)
        ),
    )

    # HTML
    html_zip = archives.read_archived_html(html_zip_file, html_regex)
    html_tar = archives.read_archived_html(html_tar_file, html_regex)
    ci.assert_html_equal(html_ok, html_zip)
    ci.assert_html_equal(html_ok, html_tar)
    ci.assert_html_equal(
        html_ok,
        archives.read_archived_html(
            html_tar_file,
            html_regex,
            file_list=archives.get_archived_file_list(html_tar_file),
        ),
    )


@s3_env
def test_archived_file_errors(tmp_path, landsat_zip, landsat_tar_gz, landsat_7z):
    xml_name = "LM05_L1TP_200030_20121230_20200820_02_T2_MTL.xml"
    xml_regex = f".*{xml_name}"

    # ERRORS
    with pytest.raises(TypeError):
        archives.read_archived_file(landsat_tar_gz, xml_regex)
    with pytest.raises(TypeError):
        archives.read_archived_file(landsat_7z, xml_regex)
    with pytest.raises(FileNotFoundError):
        archives.read_archived_file(landsat_zip, "cdzeferf")

    # Refused before any download: a cloud path that doesn't exist must still raise
    # the format error (touching S3 would fail with a credentials/endpoint error)
    with pytest.raises(TypeError, match="too slow"):
        archives.read_archived_file("s3://sertit-ci/does_not_exist.tar.gz", xml_regex)


@s3_env
def test_archived_files_errors(landsat_prod, landsat_zip, landsat_tar_gz, landsat_7z):
    # Archive file
    tif_name = "LM05_L1TP_200030_20121230_20200820_02_T2_QA_RADSAT.TIF"
    tif_regex = f".*{tif_name}"

    # ERRORS
    with pytest.raises(TypeError):
        archives.get_archived_rio_path(landsat_tar_gz, tif_regex)
    with pytest.raises(TypeError):
        archives.get_archived_rio_path(landsat_7z, tif_regex)
    with pytest.raises(FileNotFoundError):
        archives.get_archived_rio_path(landsat_zip, "cdzeferf")

    # Rasterio
    with pytest.raises(TypeError):
        archives.get_archived_rio_path(landsat_tar_gz, tif_regex)


@s3_env
def test_deprecated_functions(tmp_path, landsat_prod, landsat_zip):
    """Test that the deprecated archive functions in 'files' and 'path' still work and warn"""
    tif_name = "LM05_L1TP_200030_20121230_20200820_02_T2_QA_RADSAT.TIF"
    tif_regex = f".*{tif_name}"
    xml_name = "LM05_L1TP_200030_20121230_20200820_02_T2_MTL.xml"
    zip_file = files_path().joinpath("test_zip.zip")
    core_dir = files_path().joinpath("core")

    # 'path' deprecated functions
    with pytest.warns(DeprecationWarning, match="get_archived_file_list"):
        file_list = path.get_archived_file_list(landsat_zip)
    ci.assert_val(
        file_list,
        archives.get_archived_file_list(landsat_zip),
        "get_archived_file_list",
    )

    with pytest.warns(DeprecationWarning, match="get_archived_path"):
        archived_path = path.get_archived_path(landsat_zip, tif_regex)
    ci.assert_val(
        archived_path,
        archives.get_archived_path(landsat_zip, tif_regex),
        "get_archived_path",
    )

    with pytest.warns(DeprecationWarning, match="get_archived_rio_path"):
        rio_path = path.get_archived_rio_path(landsat_zip, tif_regex)
    ci.assert_raster_equal(landsat_prod.joinpath(tif_name), rio_path)

    # 'files' deprecated functions
    with pytest.warns(DeprecationWarning, match="extract_file"):
        extracted = files.extract_file(zip_file, tmp_path / "extracted")
    ci.assert_dir_equal(core_dir, extracted)

    with pytest.warns(DeprecationWarning, match="extract_files"):
        extracted_list = files.extract_files(
            [zip_file], tmp_path / "extracted2", overwrite=True
        )
    ci.assert_val(len(extracted_list), 1, "extract_files")

    with pytest.warns(DeprecationWarning, match="read_archived_file"):
        archived_file = files.read_archived_file(landsat_zip, f".*{xml_name}")
    with pytest.warns(DeprecationWarning, match="read_archived_xml"):
        archived_xml = files.read_archived_xml(landsat_zip, f".*{xml_name}")
    ci.assert_xml_equal(etree.fromstring(archived_file), archived_xml)

    html_zip_file = files_path().joinpath("productPreview.zip")
    with pytest.warns(DeprecationWarning, match="read_archived_html"):
        archived_html = files.read_archived_html(html_zip_file, ".*productPreview.html")
    assert isinstance(archived_html, html.HtmlElement)

    # Archive
    archive_base = str(tmp_path / "archive")
    with pytest.warns(DeprecationWarning, match="archive"):
        archive_fn = files.archive(folder_path=core_dir, archive_path=archive_base)
    out = archives.extract_file(archive_fn, tmp_path / "arch_out")
    out_dir = path.listdir_abspath(out)[0]
    ci.assert_dir_equal(core_dir, out_dir)

    # Add to zip
    core_copy = files.copy(core_dir, tmp_path / "core2")
    with pytest.warns(DeprecationWarning, match="add_to_zip"):
        zip_out = files.add_to_zip(archive_fn, core_copy)
    ci.assert_val(zip_out.name, "archive.zip", "add_to_zip returns the updated zip")
