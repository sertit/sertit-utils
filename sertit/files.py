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
"""Tools for paths and files"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from datetime import date, datetime
from enum import Enum
from json import JSONDecoder, JSONEncoder
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import dill
import numpy as np
import yaml
from packaging.version import Version
from upath import UPath

from sertit import AnyPath, archives, misc, path, s3
from sertit.logs import SU_NAME
from sertit.path import is_cloud_path
from sertit.strings import DATE_FORMAT

if TYPE_CHECKING:
    from lxml import etree, html

    from sertit.types import AnyPathStrType, AnyPathType

LOGGER = logging.getLogger(SU_NAME)


def remove(path: AnyPathStrType) -> None:
    """
    Deletes a file or a directory (recursively) using :code:`shutil.rmtree` or :code:`unlink`,
    or fsspec's :code:`rm` for cloud paths (recursive for directories).

    Args:
        path (:any:`AnyPathStrType`): Path to be removed

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path_to_remove = AnyPath(tmp) / "to_remove.txt"
        ...     _ = path_to_remove.write_text("x")
        ...     remove(path_to_remove)
        ...     path_to_remove.exists()
        False
    """
    path = AnyPath(path)
    if not path.exists():
        LOGGER.debug(f"Non-existing {path}")

    elif path.is_dir():
        try:
            if is_cloud_path(path):
                # shutil cannot handle cloud paths: remove recursively through fsspec
                path.fs.rm(str(path), recursive=True)
            else:
                shutil.rmtree(str(path))
        except OSError:  # pragma: no cover
            LOGGER.debug(f"Impossible to remove the directory {path}", exc_info=True)

    elif path.is_file():
        try:
            path.unlink()
        except OSError:  # pragma: no cover
            LOGGER.debug(f"Impossible to remove the file {path}", exc_info=True)


def remove_by_pattern(
    directory: AnyPathStrType,
    name_with_wildcard: str = "*",
    extension: str | None = None,
) -> None:
    """
    Remove files corresponding to a pattern from a directory.

    Args:
        directory (:any:`AnyPathStrType`): Directory where to find the files
        name_with_wildcard (str): Filename (wildcards accepted)
        extension (str): Extension wanted, optional. With or without point. (yaml or .yaml accepted)

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     directory = AnyPath(tmp)
        ...     for f in ("huhu.exe", "blabla.geojson", "haha.txt"):
        ...         _ = (directory / f).write_text("x")
        ...     remove_by_pattern(directory, "blabla*")  # Removes also directories
        ...     names = sorted(p.name for p in directory.iterdir())
        ...
        >>> names
        ['haha.txt', 'huhu.exe']
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     directory = AnyPath(tmp)
        ...     for f in ("huhu.exe", "haha.txt"):
        ...         _ = (directory / f).write_text("x")
        ...     remove_by_pattern(directory, "*", extension="txt")
        ...     names = sorted(p.name for p in directory.iterdir())
        ...
        >>> names
        ['huhu.exe']
    """
    directory = AnyPath(directory)
    if extension and not extension.startswith("."):
        extension = "." + extension

    file_list = directory.glob(name_with_wildcard + (extension or ""))
    for file in file_list:
        remove(file)


def copy(src: AnyPathStrType, dst: AnyPathStrType) -> AnyPathType:
    """
    Copy a file or a directory (recursively) with :code:`copytree` or :code:`copy2`.

    Args:
        src (:any:`AnyPathStrType`): Source Path
        dst (:any:`AnyPathStrType`): Destination Path (file or folder)

    Returns:
        AnyPathType: New path

    Example:
        >>> # Copy a directory
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     src = base / "copy"
        ...     src.mkdir()
        ...     _ = (src / "f.txt").write_text("x")
        ...     res = copy(src, base / "output" / "copy")
        ...
        >>> res.name
        'copy'

        >>> # Copy a file
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     _ = (src := base / "copy.txt").write_text("content")
        ...     dst = base / "output"
        ...     dst.mkdir()
        ...     res = copy(src, dst / "huhu.txt")
        ...     (res.name, res.read_text())  # with the content of copy.txt
        ('huhu.txt', 'content')
    """
    src = AnyPath(src)

    out: AnyPathType
    if path.is_cloud_path(src):
        out = AnyPath(s3.download(src, dst))
    else:
        try:
            if src.is_dir():
                out = AnyPath(shutil.copytree(str(src), str(dst)))
            elif os.path.isfile(str(src)):
                out = AnyPath(shutil.copy2(str(src), str(dst)))
        except shutil.Error:  # pragma: no cover
            LOGGER.debug("Error in copy!", exc_info=True)
            out = src
            # eg. source or destination doesn't exist
        except OSError as ex:
            raise OSError(f"Copy error: {ex.strerror}") from ex

    return out


# subclass JSONDecoder
class CustomDecoder(JSONDecoder):
    """Decoder for JSON with methods for datetimes"""

    # Override the default method
    def __init__(self, *args, **kwargs):
        super().__init__(*args, object_hook=self._object_hook, **kwargs)

    def _object_hook(self, obj: Any):
        """
        Overload of object_hook function that deals with :code:`datetime.datetime`

        Args:
            obj (dict): Dict containing objects to decode from JSON

        Returns:
            dict: Dict with decoded object
        """
        for key, val in obj.items():
            if isinstance(val, str):
                try:
                    # Datetime -> Encoder saves dates as isoformat: "%Y-%m-%dT%H:%M:%S" (DATE_FORMAT)
                    # Isoformat in Python 3.11 has been extended and has too many ways of reading datetimes
                    # We just want the one reading the output of 'save_json' (see the encoder)
                    # See controversy here: https://github.com/python/cpython/issues/107779
                    obj[key] = datetime.strptime(val, DATE_FORMAT)
                except ValueError:
                    try:
                        if "." in val:
                            # We have microseconds...
                            obj[key] = datetime.strptime(val, DATE_FORMAT + ".%f")
                        else:
                            # Date -> Encoder saves date as isoformat: %Y-%m-%d
                            obj[key] = datetime.strptime(val, "%Y-%m-%d").date()
                    except ValueError:
                        obj[key] = val
            else:
                obj[key] = val
        return obj


# subclass JSONEncoder
class CustomJsonEncoder(JSONEncoder):
    """Encoder for JSON with methods for datetimes and np.int64"""

    # pylint: disable=W0221
    def default(self, o: Any) -> Any:
        """Overload of the default method"""
        if isinstance(o, (date, datetime)):
            return o.isoformat()
        elif isinstance(o, (np.int64, np.int32)):
            return int(o)
        elif isinstance(o, Enum):
            return o.value
        elif isinstance(o, set | Path) or path.is_cloud_path(o):
            return str(o)
        else:
            return json.JSONEncoder.default(self, o)


def read_json(json_file: AnyPathStrType, print_file: bool = True) -> dict[str, Any]:
    """
    Read a JSON file

    Args:
        json_file (:any:`AnyPathStrType`): Path to JSON file
        print_file (bool):  Print the configuration file

    Returns:
        dict: JSON data

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     json_path = AnyPath(tmp) / "json.json"
        ...     _ = json_path.write_text('{"A": 1, "B": 2}')
        ...     read_json(json_path, print_file=False)
        {'A': 1, 'B': 2}
    """

    with AnyPath(json_file).open() as file:
        data = json.load(file, cls=CustomDecoder)
        if print_file:
            LOGGER.debug(
                f"Configuration file {json_file} contains:\n{json.dumps(data, indent=3, cls=CustomJsonEncoder)}"
            )
    return data


@misc.strip_kwargs
def save_json(json_dict: dict[str, Any], output_json: AnyPathStrType, **kwargs) -> None:
    """
    .. versionchanged:: 1.32.0
       The order of the function has changed. Please set json_dict in first!

    Save a JSON file, with datetime, numpy types and Enum management.

    Args:
        json_dict (dict): Json dictionary
        output_json (:any:`AnyPathStrType`): Output file
        **kwargs: Other :code:`json.dump` arguments
            Arguments it doesn't accept are warned and dropped

    Example:
        >>> class SomeEnum(Enum):
        ...     SOME_NAME = "some_name"
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     output_json = AnyPath(tmp) / "json.json"
        ...     json_dict = {"A": np.int64(1), "C": SomeEnum.SOME_NAME}
        ...     save_json(json_dict, output_json)
        ...     read_json(output_json, print_file=False)
        {'A': 1, 'C': 'some_name'}
    """
    kwargs["indent"] = kwargs.get("indent", 3)
    kwargs["cls"] = kwargs.get("cls", CustomJsonEncoder)

    with AnyPath(output_json).open("w") as output_file:
        # Options json.dump doesn't accept are handled by 'strip_kwargs'
        json.dump(json_dict, output_file, **kwargs)


def _represent_paths(dumper, data):
    return dumper.represent_str(str(data))


def _represent_np_types(dumper, data):
    if isinstance(data, (np.integer, np.floating, np.bool_)):
        # Use .item() to convert to Python scalar
        return dumper.represent_data(data.item())
    else:
        # Fallback for other NumPy types (e.g., complex)
        return dumper.represent_str(str(data))


def _represent_enums(dumper, data):
    return dumper.represent_str(str(data.value))


class CustomYamlDumper(yaml.SafeDumper):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Register representers
        self.add_multi_representer(Path, _represent_paths)
        self.add_multi_representer(UPath, _represent_paths)
        self.add_multi_representer(np.number, _represent_np_types)
        self.add_multi_representer(Enum, _represent_enums)


def read_yaml(yaml_file: AnyPathStrType, print_file: bool = True) -> dict[str, Any]:
    """
    Read a YAML file

    Args:
        yaml_file (:any:`AnyPathStrType`): Path to YAML file
        print_file (bool):  Print the configuration file

    Returns:
        dict: YAML data

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     yaml_path = AnyPath(tmp) / "yaml.yaml"
        ...     _ = yaml_path.write_text("A: 1\\nB: 2\\n")
        ...     read_yaml(yaml_path, print_file=False)
        {'A': 1, 'B': 2}
    """
    with AnyPath(yaml_file).open() as f:
        data = yaml.safe_load(f)
        if print_file:
            LOGGER.debug(
                f"Configuration file {yaml_file} contains:\n{yaml.dump(data, indent=2, Dumper=CustomYamlDumper)}"
            )
    return data


@misc.strip_kwargs
def save_yaml(yaml_dict: dict[str, Any], output_yaml: AnyPathStrType, **kwargs) -> None:
    """
    Save a YAML file

    Args:
        yaml_dict (dict): YAML dictionary
        output_yaml (:any:`AnyPathStrType`): Output file
        **kwargs: Other :code:`yaml.dump` arguments
            Arguments it doesn't accept are warned and dropped

    Example:
        >>> class SomeEnum(Enum):
        ...     SOME_NAME = "some_name"
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     output_yaml = AnyPath(tmp) / "yaml.yaml"
        ...     yaml_dict = {"A": np.int64(1), "C": SomeEnum.SOME_NAME}
        ...     save_yaml(yaml_dict, output_yaml)
        ...     read_yaml(output_yaml, print_file=False)
        {'A': 1, 'C': 'some_name'}
    """
    kwargs["indent"] = kwargs.get("indent", 2)
    kwargs["Dumper"] = kwargs.get("Dumper", CustomYamlDumper)

    with AnyPath(output_yaml).open("w") as output_file:
        # Options yaml.dump doesn't accept are handled by 'strip_kwargs'
        yaml.dump(yaml_dict, output_file, **kwargs)


@misc.strip_kwargs
def save_obj(obj: Any, path: AnyPathStrType, **kwargs) -> None:
    """
    Save an object as a pickle (can save any Python objects).

    Args:
        obj (Any): Any object serializable
        path (:any:`AnyPathStrType`): Path where to write the pickle
        **kwargs: Other :code:`dill.dump` arguments
            Arguments it doesn't accept are warned and dropped

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     output_pkl = AnyPath(tmp) / "obj.pkl"
        ...     save_obj({"A": [1, 2, 3], "B": datetime(2020, 1, 1)}, output_pkl)
    """
    with AnyPath(path).open("wb+") as file:
        # Options dill.dump doesn't accept are handled by 'strip_kwargs'
        dill.dump(obj, file, **kwargs)


def load_obj(path: AnyPathStrType) -> Any:
    """
    Load a pickled object.

    Args:
        path (:any:`AnyPathStrType`): Path of the pickle

    Returns:
        object (Any): Pickled object

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     output_pkl = AnyPath(tmp) / "obj.pkl"
        ...     save_obj({"A": [1, 2, 3]}, output_pkl)
        ...     load_obj(output_pkl)
        {'A': [1, 2, 3]}

    """
    with AnyPath(path).open("rb") as file:
        return dill.load(file)


# pylint: disable=E1121
def hash_file_content(file_content: str, len_param: int = 5) -> str:
    """
    Hash a file into a unique str.

    Args:
        file_content (str): File content
        len_param (int): Length parameter for the hash (length of the key will be 2x this number)

    Returns:
        str: Hashed file content

    Example:
        >>> hash_file_content("abc")
        '4833666013'
    """
    hasher = hashlib.shake_256()
    hasher.update(str.encode(file_content))
    return hasher.hexdigest(len_param)


# -----------------------------------------------------------------------------
# Deprecated archive functions, moved to the 'archives' module
# -----------------------------------------------------------------------------


@misc.deprecate(
    removal_version=Version("2.1.0"), details="Use 'archives.extract_file' instead."
)
def extract_file(
    file_path: AnyPathStrType, output: AnyPathStrType, overwrite: bool = False
) -> AnyPathType:
    """
    Extract an archived file (zip or others).

    Moved to :func:`sertit.archives.extract_file`.
    """
    return archives.extract_file(file_path, output, overwrite)


@misc.deprecate(
    removal_version=Version("2.1.0"), details="Use 'archives.extract_files' instead."
)
def extract_files(
    archives_list: list[AnyPathStrType], output: AnyPathStrType, overwrite: bool = False
) -> list[AnyPathType]:
    """
    Extract all archived files. Overwrites if specified.

    Moved to :func:`sertit.archives.extract_files`.
    """
    return archives.extract_files(archives_list, output, overwrite)


@misc.deprecate(
    removal_version=Version("2.1.0"),
    details="Use 'archives.read_archived_file' instead.",
)
def read_archived_file(
    archive_path: AnyPathStrType, regex: str, file_list: list[str] | None = None
) -> bytes:
    """
    Read archived file (in bytes) from :code:`zip` or :code:`tar` archives.

    Moved to :func:`sertit.archives.read_archived_file`.
    """
    return archives.read_archived_file(archive_path, regex, file_list=file_list)


@misc.deprecate(
    removal_version=Version("2.1.0"),
    details="Use 'archives.read_archived_xml' instead.",
)
def read_archived_xml(
    archive_path: AnyPathStrType,
    regex: str,
    file_list: list[str] | None = None,
    **kwargs,
) -> etree._Element:
    """
    Read archived XML from :code:`zip` or :code:`tar` archives.

    Moved to :func:`sertit.archives.read_archived_xml`.
    """
    return archives.read_archived_xml(
        archive_path, regex=regex, file_list=file_list, **kwargs
    )


@misc.deprecate(
    removal_version=Version("2.1.0"),
    details="Use 'archives.read_archived_html' instead.",
)
def read_archived_html(
    archive_path: AnyPathStrType, regex: str, file_list: list[str] | None = None
) -> html.HtmlElement:
    """
    Read archived HTML from :code:`zip` or :code:`tar` archives.

    Moved to :func:`sertit.archives.read_archived_html`.
    """
    return archives.read_archived_html(archive_path, regex, file_list=file_list)


@misc.deprecate(
    removal_version=Version("2.1.0"), details="Use 'archives.archive' instead."
)
def archive(
    folder_path: AnyPathStrType,
    archive_path: AnyPathStrType,
    fmt: Literal["zip", "tar", "gztar", "bztar", "xztar"] = "zip",
) -> AnyPathType:
    """
    Archives a folder recursively.

    Moved to :func:`sertit.archives.archive`.
    """
    return archives.archive(folder_path, archive_path, fmt)


@misc.deprecate(
    removal_version=Version("2.1.0"), details="Use 'archives.add_to_zip' instead."
)
def add_to_zip(
    zip_path: AnyPathStrType, dirs_to_add: list[AnyPathStrType] | AnyPathStrType
) -> AnyPathType:
    """
    Add folders to an already existing zip file (recursively).

    Moved to :func:`sertit.archives.add_to_zip`.
    """
    return archives.add_to_zip(zip_path, dirs_to_add)
