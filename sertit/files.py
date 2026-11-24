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

import hashlib
import json
import logging
import os
import re
import shutil
import tarfile
import tempfile
import zipfile
from datetime import date, datetime
from enum import Enum
from json import JSONDecoder, JSONEncoder
from pathlib import Path
from typing import Any

import dill
import numpy as np
import yaml
from cloudpathlib import CloudPath
from lxml import etree, html
from tqdm import tqdm

from sertit import AnyPath, misc, path
from sertit.logs import SU_NAME
from sertit.strings import DATE_FORMAT
from sertit.types import AnyPathStrType, AnyPathType

LOGGER = logging.getLogger(SU_NAME)


def extract_file(
    file_path: AnyPathStrType,
    output: AnyPathStrType,
    overwrite: bool = False,
) -> AnyPathType:
    """
    Extract an archived file (zip, tar, tar.gz or 7z). Overwrites if specified.
    If the archive does not contain a root directory with the name of the archive (without the extension), it is created.

    Args:
        file_path (AnyPathStrType): Archive file path
        output (AnyPathStrType): Output where to put the extracted directory
        overwrite (bool): Overwrite found extracted directory

    Returns:
        AnyPathType: Extracted directory path

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     file_path = base / "zip.zip"
        ...     with zipfile.ZipFile(file_path, "w") as z:
        ...         z.writestr("content.txt", "hello")
        ...     extract_file(file_path, base / "output", overwrite=True).name
        'zip'
    """
    # Convert to path
    file_path = AnyPath(file_path)
    output = AnyPath(output)

    # In case a folder is given, returns it (this means that the file is already extracted)
    if file_path.is_dir():
        return file_path

    # Beware with .SEN3 and .SAFE extensions
    archive_output = output.joinpath(path.get_filename(file_path))

    # In case not overwrite and the extracted directory already exists
    if not overwrite and archive_output.exists():
        LOGGER.debug(
            f"Already existing extracted {archive_output}. It won't be overwritten."
        )
        return archive_output

    def extract_sub_dir(arch, filename_list):
        top_level_files = list({item.split("/")[0] for item in filename_list})

        # When the only root directory in the archive has the right name, we don't have to create it
        if len(top_level_files) == 1 and archive_output.name == path.get_filename(
            top_level_files[0]
        ):
            arch.extractall(archive_output.parent)
            archive_output.parent.joinpath(top_level_files[0]).rename(archive_output)
        else:
            arch.extractall(archive_output)

    # Manage archive type
    if file_path.suffix == ".zip":
        with zipfile.ZipFile(file_path, "r") as zip_file:
            extract_sub_dir(zip_file, zip_file.namelist())
    elif file_path.suffix == ".tar" or file_path.suffixes == [".tar", ".gz"]:
        with tarfile.open(file_path, "r") as tar_file:
            extract_sub_dir(tar_file, tar_file.getnames())
    elif file_path.suffix == ".7z":
        try:  # pragma: no cover
            import py7zr

            with py7zr.SevenZipFile(file_path, "r") as z7_file:
                extract_sub_dir(z7_file, z7_file.getnames())
        except ModuleNotFoundError as exc:
            raise TypeError("Please install 'py7zr' to extract .7z files") from exc
    else:
        raise TypeError(
            f"Only .zip, .tar, .tar.gz and .7z files can be extracted, not {file_path}"
        )

    return archive_output


def extract_files(
    archives: list, output: AnyPathStrType, overwrite: bool = False
) -> list:
    """
    Extract all archived files. Overwrites if specified.

    Args:
        archives (list[str]): List of archives to be extracted
        output (AnyPathStrType): Output folder where extracted files will be written
        overwrite (bool): Overwrite found extracted directories

    Returns:
        list: Extracted directories (even pre-existing ones)

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     archives = []
        ...     for n in ("zip1", "zip2"):
        ...         with zipfile.ZipFile(base / f"{n}.zip", "w") as z:
        ...             z.writestr(f"{n}.txt", "x")
        ...         archives.append(str(base / f"{n}.zip"))
        ...     [p.name for p in extract_files(archives, base / "output", overwrite=True)]
        ['zip1', 'zip2']
    """
    LOGGER.info(f"Extracting products in {output}")
    progress_bar = tqdm(archives)
    extracts = []
    for arch in progress_bar:
        progress_bar.set_description(f"Extracting product {os.path.basename(arch)}")
        extracts.append(extract_file(arch, output, overwrite))

    return extracts


def read_archived_file(
    archive_path: AnyPathStrType, regex: str, file_list: list = None
) -> bytes:
    """
    Read archived file (in bytes) from :code:`zip` or :code:`tar` archives.

    You can use this `site <https://regexr.com/>`_ to build your regex.

    Args:
        archive_path (AnyPathStrType): Archive path
        regex (str): Regex (used by re) as it can be found in the getmembers() list
        file_list (list): List of files contained in the archive. Optional, if not given it will be re-computed.

    Returns:
         bytes: Archived file in bytes

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     arch = base / "arch.zip"
        ...     with zipfile.ZipFile(arch, "w") as z:
        ...         z.writestr("data.txt", "abc123")
        ...     read_archived_file(arch, ".*data.txt").decode()
        'abc123'
    """
    archive_path = AnyPath(archive_path)

    # Compile regex
    regex = re.compile(regex)

    # Open tar and zip XML
    try:
        # Use this fct to manage tar.gz files (.suffix only returns .gz)
        ext = path.get_ext(archive_path)

        # use 'ext.endswith' to handle cases like SAFE.zip...
        if ext.endswith("tar"):
            with tarfile.open(archive_path) as tar_ds:
                # file_list is not very useful for TAR files...
                if file_list is None:
                    tar_mb = tar_ds.getmembers()
                    file_list = [mb.name for mb in tar_mb]
                name = list(filter(regex.match, file_list))[0]
                tarinfo = tar_ds.getmember(name)
                file_str = tar_ds.extractfile(tarinfo).read()
        elif ext.endswith("zip"):
            with zipfile.ZipFile(archive_path) as zip_ds:
                if file_list is None:
                    file_list = [f.filename for f in zip_ds.filelist]
                name = list(filter(regex.match, file_list))[0]
                file_str = zip_ds.read(name)

        elif ext.endswith("tar.gz"):
            raise TypeError(
                ".tar.gz files are too slow to read from inside the archive. Please extract them instead."
            )
        else:
            raise TypeError(
                "Only .zip and .tar files can be read from inside their archive."
            )
    except IndexError as exc:
        raise FileNotFoundError(
            f"Impossible to find file {regex} in {path.get_filename(archive_path)}"
        ) from exc

    return file_str


def read_archived_xml(
    archive_path: AnyPathStrType, regex: str = None, file_list: list = None, **kwargs
) -> etree._Element:
    """
    Read archived XML from :code:`zip` or :code:`tar` archives.

    You can use this `site <https://regexr.com/>`_ to build your regex.

    Args:
        archive_path (AnyPathStrType): Archive path
        regex (str): XML regex (used by re) as it can be found in the getmembers() list
        file_list (list): List of files contained in the archive. Optional, if not given it will be re-computed.

    Returns:
         etree._Element: XML file

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     arch = base / "arch.zip"
        ...     with zipfile.ZipFile(arch, "w") as z:
        ...         z.writestr("meta.xml", "<root><A>1</A></root>")
        ...     read_archived_xml(arch, ".*meta.xml").tag
        'root'
    """
    xml_bytes = read_archived_file(archive_path, regex=regex, file_list=file_list)

    return etree.fromstring(xml_bytes)


def read_archived_html(
    archive_path: AnyPathStrType, regex: str, file_list: list = None
) -> html.HtmlElement:
    """
    Read archived HTML from :code:`zip` or :code:`tar` archives.

    You can use this `site <https://regexr.com/>`_ to build your regex.

    Args:
        archive_path (AnyPathStrType): Archive path
        regex (str): HTML regex (used by re) as it can be found in the getmembers() list
        file_list (list): List of files contained in the archive. Optional, if not given it will be re-computed.

    Returns:
         html.HtmlElement: HTML file

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     arch = base / "arch.zip"
        ...     with zipfile.ZipFile(arch, "w") as z:
        ...         z.writestr("page.html", "<html><body>hi</body></html>")
        ...     read_archived_html(arch, ".*page.html").tag
        'html'
    """
    html_bytes = read_archived_file(archive_path, regex, file_list=file_list)

    return html.fromstring(html_bytes)


def archive(
    folder_path: AnyPathStrType,
    archive_path: AnyPathStrType,
    fmt: str = "zip",
) -> AnyPathType:
    """
    Archives a folder recursively.

    Args:
        folder_path (AnyPathStrType): Folder to archive
        archive_path (AnyPathStrType): Archive path, with or without extension
        fmt (str): Format of the archive, used by :code:`shutil.make_archive`.
            Choose among: :code:`zip`, :code:`tar`, :code:`gztar`, :code:`bztar`, :code:`xztar`.

    Returns:
        AnyPathType: Archive file path

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     folder_path = base / "folder_to_archive"
        ...     folder_path.mkdir()
        ...     _ = (folder_path / "f.txt").write_text("x")
        ...     res = archive(folder_path, base / "out" / "folder_to_archive", fmt="gztar")
        ...
        >>> res.name
        'folder_to_archive.tar.gz'
    """
    archive_path = AnyPath(archive_path)
    folder_path = AnyPath(folder_path)

    tmp_dir = None
    if path.is_cloud_path(folder_path):
        tmp_dir = tempfile.TemporaryDirectory()
        folder_path = folder_path.download_to(tmp_dir.name)

    # Shutil make_archive needs a path without extension
    archive_base = os.path.splitext(archive_path)[0]

    # Archive the folder
    archive_fn = shutil.make_archive(
        archive_base,
        format=fmt,
        root_dir=folder_path.parent,
        base_dir=folder_path.name,
    )

    if tmp_dir is not None:
        tmp_dir.cleanup()

    return AnyPath(archive_fn)


def add_to_zip(
    zip_path: AnyPathStrType,
    dirs_to_add: list | AnyPathStrType,
) -> AnyPathType:
    """
    Add folders to an already existing zip file (recursively).

    Args:
        zip_path (AnyPathStrType): Already existing zip file
        dirs_to_add (list | AnyPathStrType): Directories to add

    Returns:
        AnyPathType: Updated zip_path

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     zip_path = base / "zip.zip"
        ...     with zipfile.ZipFile(zip_path, "w") as z:
        ...         _ = z.writestr("original.txt", "o")
        ...     dir1 = base / "dir1"
        ...     dir1.mkdir()
        ...     _ = (dir1 / "a.txt").write_text("a")
        ...     res = add_to_zip(zip_path, [dir1])
        ...
        >>> res.name  # the zip now contains dir1
        'zip.zip'
    """
    zip_path = AnyPath(zip_path)

    # If the zip is on the cloud, cache it (zipfile doesn't like cloud paths)
    if path.is_cloud_path(zip_path):
        zip_path = AnyPath(zip_path.fspath)

    # Check if existing zipfile
    if not zip_path.is_file():
        raise FileNotFoundError(f"Non existing {zip_path}")

    # Convert to list if needed
    if not isinstance(dirs_to_add, list):
        dirs_to_add = [dirs_to_add]

    # Add all folders to the existing zip
    # Forced to use ZipFile because make_archive only works with one folder and not existing zipfile
    with zipfile.ZipFile(zip_path, "a") as zip_file:
        progress_bar = tqdm(dirs_to_add)
        for dir_to_add_path in progress_bar:
            # Just to be sure, use str instead of Paths
            if isinstance(dir_to_add_path, Path):
                dir_to_add = str(dir_to_add_path)
            elif path.is_cloud_path(dir_to_add_path):
                dir_to_add = dir_to_add_path.fspath
            else:
                dir_to_add = dir_to_add_path

            progress_bar.set_description(
                f"Adding {os.path.basename(dir_to_add)} to {os.path.basename(zip_path)}"
            )
            tmp = tempfile.TemporaryDirectory()
            if os.path.isfile(dir_to_add):
                dir_to_add = extract_file(dir_to_add, tmp.name)

            for root, _, files in os.walk(dir_to_add):
                base_path = os.path.join(dir_to_add, "..")

                # Write dir (in namelist at least)
                zip_file.write(root, os.path.relpath(root, base_path))

                # Write files
                for file in files:
                    zip_file.write(
                        os.path.join(root, file),
                        os.path.relpath(
                            os.path.join(root, file), os.path.join(dir_to_add, "..")
                        ),
                    )

            # Clean tmp
            tmp.cleanup()

    return zip_path


def remove(path: AnyPathStrType) -> None:
    """
    Deletes a file or a directory (recursively) using :code:`shutil.rmtree` or :code:`os.remove`.

    Args:
        path (AnyPathStrType): Path to be removed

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
        LOGGER.debug(f"Non existing {path}")

    elif path.is_dir():
        try:
            shutil.rmtree(path)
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
    extension: str = None,
) -> None:
    """
    Remove files corresponding to a pattern from a directory.

    Args:
        directory (AnyPathStrType): Directory where to find the files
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
        src (AnyPathStrType): Source Path
        dst (AnyPathStrType): Destination Path (file or folder)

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

    if path.is_cloud_path(src):
        out = src.download_to(dst)
    else:
        out = None
        try:
            if src.is_dir():
                out = AnyPath(shutil.copytree(src, dst))
            elif os.path.isfile(src):
                out = AnyPath(shutil.copy2(src, dst))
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
        super().__init__(*args, object_hook=self.object_hook, **kwargs)

    def object_hook(self, obj: Any):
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
    def default(self, obj):
        """Overload of the default method"""
        if isinstance(obj, (date, datetime)):
            out = obj.isoformat()
        elif isinstance(obj, (np.int64, np.int32)):
            out = int(obj)
        elif isinstance(obj, Enum):
            out = obj.value
        elif isinstance(obj, set | Path) or path.is_cloud_path(obj):
            out = str(obj)
        else:
            out = json.JSONEncoder.default(self, obj)

        return out


def read_json(json_file: AnyPathStrType, print_file: bool = True) -> dict:
    """
    Read a JSON file

    Args:
        json_file (AnyPathStrType): Path to JSON file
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

    with open(json_file) as file:
        data = json.load(file, cls=CustomDecoder)
        if print_file:
            LOGGER.debug(
                f"Configuration file {json_file} contains:\n{json.dumps(data, indent=3, cls=CustomJsonEncoder)}"
            )
    return data


@misc.strip_kwargs
def save_json(json_dict: dict, output_json: AnyPathStrType, **kwargs) -> None:
    """
    .. versionchanged:: 1.32.0
       The order of the function has changed. Please set json_dict in first!

    Save a JSON file, with datetime, numpy types and Enum management.

    Args:
        json_dict (dict): Json dictionary
        output_json (AnyPathStrType): Output file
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

    with open(output_json, "w") as output_file:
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
        self.add_multi_representer(CloudPath, _represent_paths)
        self.add_multi_representer(np.number, _represent_np_types)
        self.add_multi_representer(Enum, _represent_enums)


def read_yaml(yaml_file: AnyPathStrType, print_file: bool = True) -> dict:
    """
    Read a YAML file

    Args:
        yaml_file (AnyPathStrType): Path to YAML file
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
    with open(yaml_file) as f:
        data = yaml.safe_load(f)
        if print_file:
            LOGGER.debug(
                f"Configuration file {yaml_file} contains:\n{yaml.dump(data, indent=2, Dumper=CustomYamlDumper)}"
            )
    return data


@misc.strip_kwargs
def save_yaml(yaml_dict: dict, output_yaml: AnyPathStrType, **kwargs) -> None:
    """
    Save a YAML file

    Args:
        yaml_dict (dict): YAML dictionary
        output_yaml (AnyPathStrType): Output file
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

    with open(output_yaml, "w") as output_file:
        # Options yaml.dump doesn't accept are handled by 'strip_kwargs'
        yaml.dump(yaml_dict, output_file, **kwargs)


@misc.strip_kwargs
def save_obj(obj: Any, path: AnyPathStrType, **kwargs) -> None:
    """
    Save an object as a pickle (can save any Python objects).

    Args:
        obj (Any): Any object serializable
        path (AnyPathStrType): Path where to write the pickle
        **kwargs: Other :code:`dill.dump` arguments
            Arguments it doesn't accept are warned and dropped

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     output_pkl = AnyPath(tmp) / "obj.pkl"
        ...     save_obj({"A": [1, 2, 3], "B": datetime(2020, 1, 1)}, output_pkl)
    """
    with open(path, "wb+") as file:
        # Options dill.dump doesn't accept are handled by 'strip_kwargs'
        dill.dump(obj, file, **kwargs)


def load_obj(path: AnyPathStrType) -> Any:
    """
    Load a pickled object.

    Args:
        path (AnyPathStrType): Path of the pickle

    Returns:
        object (Any): Pickled object

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     output_pkl = AnyPath(tmp) / "obj.pkl"
        ...     save_obj({"A": [1, 2, 3]}, output_pkl)
        ...     load_obj(output_pkl)
        {'A': [1, 2, 3]}

    """
    with open(path, "rb") as file:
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
