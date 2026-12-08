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

import os
from datetime import date, datetime
from uuid import uuid4

import numpy as np
import pytest

from ci.script_utils import Polarization, files_path, s3_env
from sertit import AnyPath, ci, files

ci.reduce_verbosity()


def test_cp_rm(tmp_path):
    """Test CP/RM functions"""
    empty_tmp = os.listdir(tmp_path)

    # Copy file
    curr_path = os.path.realpath(__file__)
    file_1 = files.copy(curr_path, tmp_path)

    # Copy a folder onto a file: OSError: Copy error: File exists
    with pytest.raises(OSError):
        files.copy(tmp_path, file_1)

    file_2 = files.copy(curr_path, os.path.join(tmp_path, "test_pattern.py"))

    # Copy dir
    dir_path = os.path.dirname(curr_path)
    test_dir = files.copy(dir_path, os.path.join(tmp_path, os.path.basename(dir_path)))

    # Test copy
    assert os.path.isfile(file_1)
    assert os.path.isfile(file_2)
    assert os.path.isdir(test_dir)

    # Remove file
    files.remove(file_1)
    files.remove("non_existing_file.txt")
    files.remove_by_pattern(tmp_path, name_with_wildcard="*pattern*", extension="py")

    # Remove dir
    files.remove(test_dir)

    # Assert tempfile is empty
    assert os.listdir(tmp_path) == empty_tmp


@s3_env
def test_remove_cloud_dir():
    """Cloud directories are removed recursively through fsspec"""
    scratch = files_path() / f"test_remove_cloud_dir_{uuid4().hex[:8]}"
    try:
        (scratch / "sub" / "deep").mkdir(parents=True)
        (scratch / "sub" / "deep" / "f.txt").write_text("x")
        assert scratch.is_dir()

        files.remove(scratch)

        assert not scratch.exists()
    finally:
        if scratch.exists():
            scratch.fs.rm(str(scratch), recursive=True)


@s3_env
def test_copy_cloud(tmp_path):
    zip_file = files_path().joinpath("test_zip.zip")
    zip_copy = files.copy(zip_file, tmp_path)
    assert zip_copy.is_file()
    assert zip_copy.name == "test_zip.zip"


def test_json(tmp_path):
    """Test json functions"""

    test_dict = {
        "A": 3,
        "C": "m2",  # Can be parsed as a date, we do not want that !
        "D": datetime.today(),
        "Dbis": date.today(),
        "E": np.int64(15),
        "F": Polarization.vv,
        "G": True,
        "H": AnyPath("/home/data"),
        "U": 3.1415,
    }

    json_file = tmp_path / "test.json"

    # Save JSON
    files.save_json(test_dict, json_file)

    # Load JSON
    obj = files.read_json(json_file)

    assert (
        obj.pop("F") == test_dict.pop("F").value
    )  # Enum are stored following their value

    assert obj.pop("H") == str(
        test_dict.pop("H")
    )  # Enum are stored following their value
    assert obj == test_dict


def test_yaml(tmp_path):
    """Test yaml functions"""

    test_dict = {
        "A": 3,
        "C": "m2",  # Can be parsed as a date, we do not want that !
        "D": datetime.today(),
        "Dbis": date.today(),
        "E": np.int64(15),
        "Eb": np.int32(15),
        "Ec": np.float64(15.5),
        "Ed": np.float32(15.5),
        "F": Polarization.vv,
        "G": True,
        "H": AnyPath("/home/data"),
        "U": 3.1415,
    }

    yaml_file = tmp_path / "test.yaml"

    # Save JSON
    files.save_yaml(test_dict, yaml_file)

    # Load JSON
    obj = files.read_yaml(yaml_file)

    assert (
        obj.pop("F") == test_dict.pop("F").value
    )  # Enum are stored following their value

    assert obj.pop("H") == str(
        test_dict.pop("H")
    )  # Enum are stored following their value
    assert obj == test_dict


def test_pickle(tmp_path):
    """Test pickle functions"""

    test_dict = {
        "A": 3,
        "B": np.zeros((3, 3)),
        "C": "str",
        "D": datetime.today(),
        "E": np.int64(15),
    }

    pkl_file = os.path.join(tmp_path, "test.pkl")

    # Save pickle
    files.save_obj(test_dict, pkl_file)

    # Load pickle
    obj = files.load_obj(pkl_file)

    # Test (couldn't compare the dicts as they contain numpy arrays)
    np.testing.assert_equal(obj, test_dict)


def test_hash_file_content():
    """Test hash_file_content"""
    file_content = "This is a test."

    # Test
    hashed = files.hash_file_content(file_content)

    # Test
    assert hashed == "16c5bf1fc5"
