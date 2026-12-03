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
"""Tools for paths"""

import errno
import logging
import os
import pprint
import tempfile
from typing import Any

from packaging.version import Version

from sertit import AnyPath, archives, misc
from sertit.logs import SU_NAME, deprecation_warning
from sertit.types import AnyPathStrType, AnyPathType

LOGGER = logging.getLogger(SU_NAME)

REMOVED_DIR_EXTS = [".SAFE", ".SEN3", ".data"]


def get_root_path() -> AnyPathType:
    """
    Get the root path of the current disk:

    - On Linux this returns :code:`/`
    - On Windows this returns :code:`C:/` or whatever the current drive is

    Example:
        >>> get_root_path()
        "/" on Linux
        "C:/" on Windows (if you run this code from the C: drive)
    """
    return AnyPath(os.path.abspath(os.sep))


def listdir_abspath(directory: AnyPathStrType) -> list:
    """
    Get absolute path of all files in the given directory.

    It is the same function as :code:`os.listdir` but returning absolute paths.

    Args:
        directory (AnyPathStrType): Relative or absolute path to the directory to be scanned

    Returns:
        str: Absolute path of all files in the given directory

    Example:
        >>> folder = "."
        >>> listdir_abspath(folder)
        ['D:/_SERTIT_UTILS/sertit-utils/sertit/files.py',
        'D:/_SERTIT_UTILS/sertit-utils/sertit/logs.py',
        'D:/_SERTIT_UTILS/sertit-utils/sertit/misc.py',
        'D:/_SERTIT_UTILS/sertit-utils/sertit/network.py',
        'D:/_SERTIT_UTILS/sertit-utils/sertit/rasters_rio.py',
        'D:/_SERTIT_UTILS/sertit-utils/sertit/strings.py',
        'D:/_SERTIT_UTILS/sertit-utils/sertit/vectors.py',
        'D:/_SERTIT_UTILS/sertit-utils/sertit/version.py',
        'D:/_SERTIT_UTILS/sertit-utils/sertit/__init__.py']
    """
    dirpath = AnyPath(directory)

    return list(dirpath.iterdir())


def to_abspath(
    raw_path: AnyPathStrType,
    create: bool = True,
    raise_file_not_found: bool = True,
) -> AnyPathType:
    """
    Return the absolute path of the specified path and check if it exists

    If not:

    - If it is a file (aka has an extension), it raises an exception
    - If it is a folder, it creates it

    To be used with argparse to retrieve the absolute path of a file, like:

    Args:
        raw_path (AnyPathStrType): Path as a string (relative or absolute)
        create (bool): Create directory if not existing

    Returns:
        AnyPathType: Absolute path

    Example:
        >>> parser = argparse.ArgumentParser()
        >>> # Add config file path key
        >>> parser.add_argument(
        >>>     "--config",
        >>>     help="Config file path (absolute or relative)",
        >>> )
    """
    abs_path = AnyPath(raw_path).resolve()

    if not abs_path.exists():
        if abs_path.suffix:
            if raise_file_not_found:
                # If the path specifies a file (with extension), it raises an exception
                raise FileNotFoundError(f"Non existing file: {abs_path}")

        # If the path specifies a folder, it creates it
        elif create:
            abs_path.mkdir()

    return abs_path


def real_rel_path(raw_path: AnyPathStrType, start: AnyPathStrType) -> AnyPathType:
    """
    Gives the real relative path from a starting folder.
    (and not just adding :code:`../..` between the start and the target)

    Args:
        raw_path (AnyPathStrType): Path to make relative
        start (AnyPathStrType): Start, the path being relative from this folder.

    Returns:
        Relative path

    Example:
        >>> path = r'D:/_SERTIT_UTILS/sertit-utils/sertit'
        >>> start = os.path.join(".", "..", "..")
        >>> real_rel_path(path, start)
        'sertit-utils/sertit'
    """
    raw_path = AnyPath(raw_path)
    start = AnyPath(start)
    if not is_cloud_path(raw_path) and not is_cloud_path(start):
        rel_path = AnyPath(os.path.relpath(raw_path.parent, start), raw_path.name)
    else:
        rel_path = raw_path

    return rel_path


def get_filename(file_path: AnyPathStrType, other_exts: list | str = None) -> str:
    """
    Get file name (without extension) from file path.

    .. WARNING::
        - Never returns SAFE or SEN.3 extensions as part of the filename
        - To correctly handle '.' based directory names (such as :code:`HLS.L30.T42RVR.2022240T055634.v2.0`), the folder must exist! Otherwise it'll remove the ending :code:`.0`...)

    Args:
        file_path (AnyPathStrType): Absolute or relative file path (the file doesn't need to exist)
        other_exts (list | str): Other double extensions to discard

    Returns:
        str: File name (without extension)

    Example:
        >>> file_path = 'D:/path/to/filename.zip'
        >>> get_file_name(file_path)
        'filename'

        >>> file_path = 'D:/HLS.L30.T42RVR.2022240T055634.v2.0.B01.tif'
        >>> get_file_name(file_path)
        'HLS.L30.T42RVR.2022240T055634.v2.0.B01'

        >>> file_path = 'S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE.SAFE.zip'
        >>> get_file_name(file_path)
        'S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE'

        >>> folder_path = 'S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE.SAFE'
        >>> get_file_name(folder_path)
        'S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE'

        >>> file_path = 'D:/HLS.L30.T42RVR.2022240T055634.v2.0'  # Must exist
        >>> get_file_name(file_path)
        'HLS.L30.T42RVR.2022240T055634.v2.0'

        >>> file_path = 'D:/HLS.L30.T42RVR.2022240T055634.v2.0'  # If not existing...
        >>> get_file_name(file_path)
        'HLS.L30.T42RVR.2022240T055634.v2'
    """
    file_path = AnyPath(file_path)

    # We need to avoid splitext because of nested extensions such as .tar.gz
    multi_exts = [".tar.gz", ".SAFE.zip", ".SEN3.zip"]

    if other_exts is not None:
        if not isinstance(other_exts, list):
            other_exts = [other_exts]

        multi_exts += other_exts

    if any([str(file_path).endswith(ext) for ext in multi_exts]):
        filename = file_path.name.split(".")[0]
    else:
        if file_path.is_dir():
            # Manage correctly the cases like HLS.L30.T42RVR.2022240T055634.v2.0 folders (keep the last .0)
            filename = file_path.name

            # Remove SAFE, SEN, etc in case of existing dir
            for ext in REMOVED_DIR_EXTS:
                if ext in filename:
                    filename = filename.replace(ext, "")

        else:
            # Manage correctly the cases like HLS.L30.T42RVR.2022240T055634.v2.0.B01.tif files...
            filename = file_path.stem

    # get_archived_rio_path returns zip+file://{zip_path}!{file_name}
    if ".zip!" in filename:
        filename = filename.split("!")[1]

    return filename


def get_ext(
    file_path: AnyPathStrType, curate_dir_extensions=True, start_with_point: bool = True
) -> str:
    """
    Get file extension from file path.

    .. WARNING::
        - Extension is given WITHOUT THE FIRST POINT if :code:`start_with_point` is set to False
        - Handle chained extensions with :code:`gz` only.
        - Therefore zipped directory extensions such as :code:`SAFE` or :code:`SEN3` will be ignored (:code:`.SAFE.zip` will return :code:`.zip`). This is wanted.
        - Only accept :code:`SAFE`, :code:`SEN3`, :code:`data` in **existing** directory extensions if :code:`curate_dir_extensions` is True

    Args:
        file_path (AnyPathStrType): Absolute or relative file path (the file doesn't need to exist)
        curate_dir_extensions (bool): If True, only accept :code:`SAFE`, :code:`SEN3`, :code:`data` in **existing** directory extensions
        start_with_point (bool): Extensions starts with a point to follow pathlib's logic. Set it to False to get back to older behaviour

    Returns:
        str: File or directory extension

    Examples:
        >>> path = = 'D:/path/to/filename.zip'
        >>> get_ext(path)
        '.zip'

        >>> path = = 'D:/path/to/filename.zip'
        >>> get_ext(path, start_with_point=False)
        'zip'

        >>> path = = 'D:/path/to/filename.tar.gz'
        >>> get_ext(path)
        '.tar.gz'

        >>> path = = 'D:/S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE.SAFE.zip'
        >>> get_ext(path)
        '.zip'

        >>> path = 'D:/S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE.SAFE'
        >>> get_ext(path)
        '.SAFE'

        >>> path = 'D:/HLS.L30.T42RVR.2022240T055634.v2.0' # Has to truly exist
        >>> get_ext(path)
        ''

        >>> path = 'D:/HLS.L30.T42RVR.2022240T055634.v2.0'
        >>> get_ext(path, curate_dir_extensions=False)
        '.0'

        >>> path = 'D:/HLS.L30.T42RVR.2022240T055634.v2.0.B01.tif' # Has to truly exist
        >>> get_ext(path)
        '.tif'
    """
    file_path = AnyPath(file_path)
    exts = file_path.suffixes
    ending_ext = file_path.suffix

    # Handle only  chained extensions with .gz at the end (i.e .tar.gz)
    ext = "".join(exts) if len(exts) > 1 and ending_ext == ".gz" else ending_ext

    # Curate directory extensions.
    # WARNING: using is_dir() makes it work only if the directory is existing.
    if file_path.is_dir() and curate_dir_extensions:
        ext = ending_ext if ending_ext in REMOVED_DIR_EXTS else ""

    # Legacy reasons
    if not start_with_point:
        deprecation_warning(
            "In a next release, 'get_ext' will return the starting point by default to follow pathlib's logic."
        )
        ext = ext[1:]

    return ext


def find_files(
    names: list | str,
    root_paths: list | AnyPathStrType,
    max_nof_files: int = -1,
    get_as_str: bool = False,
) -> list | AnyPathType:
    """
    Returns matching files recursively from a list of root paths.

    Regex are allowed (using glob)

    Args:
        names (list | str): File names.
        root_paths (list | str): Root paths
        max_nof_files (int): Maximum number of files (set to -1 for unlimited)
        get_as_str (bool): if only one file is found, it can be retrieved as a string instead of a list

    Returns:
        list | AnyPathType: File name

    Example:
        >>> root_path = 'D:/root'
        >>> dir1_path = 'D:/root/dir1'
        >>> dir2_path = 'D:/root/dir2'
        >>>
        >>> os.listdir(dir1_path)
        ["haha.txt", "huhu.txt", "hoho.txt"]
        >>> os.listdir(dir2_path)
        ["huhu.txt", "hehe.txt"]
        >>>
        >>> find_files("huhu.txt", root_path)
        ['D:/root/dir1/huhu.txt', 'D:/root/dir2/huhu.txt']
        >>>
        >>> find_files("huhu.txt", root_path, max_nof_files=1)
        ['D:/root/dir1/huhu.txt']
        >>>
        >>> find_files("huhu.txt", root_path, max_nof_files=1, get_as_str=True)
        found = 'D:/root/dir1/huhu.txt'
    """
    paths = []

    # Transform to list
    if not isinstance(names, list):
        names = [names]

    if not isinstance(root_paths, list):
        root_paths = [root_paths]

    try:
        for root_path in root_paths:
            root_path = AnyPath(root_path)
            for name in names:
                paths += list(root_path.glob(f"**/*{name}*"))

    except StopIteration:
        pass

    # Check if found
    if not paths:
        raise FileNotFoundError(f"Files {names} not found in {root_paths}")

    if max_nof_files > 0:
        paths = paths[:max_nof_files]

    LOGGER.debug(
        f"Paths found in {root_paths} for filenames {names}:\n{pprint.pformat(paths)}"
    )

    # Get str if needed
    if len(paths) == 1 and get_as_str:
        paths = paths[0]

    return paths


# too many arguments
# pylint: disable=R0913
def get_file_in_dir(
    directory: AnyPathStrType,
    pattern_str: str,
    extension: str = None,
    filename_only: bool = False,
    get_list: bool = False,
    exact_name: bool = False,
) -> list | AnyPathType:
    """
    Get one or all matching files (pattern + extension) from inside a directory.

    Note that the pattern is a regex with glob's convention, i.e. :code:`*pattern*`.

    If :code:`exact_name` is :code:`False`, the searched pattern will be :code:`*{pattern}*.{extension}`,
    else :code:`{pattern}.{extension}`.

    Args:
        directory (str): Directory where to find the files
        pattern_str (str): Pattern wanted as a string, with glob's convention.
        extension (str): Extension wanted, optional. With or without point. (:code:`yaml` or :code:`.yaml` accepted)
        filename_only (bool): Get only the filename
        get_list (bool): Get the whole list of matching files
        exact_name (bool): Get the exact name (without adding :code:`*` before and after the given pattern)

    Returns:
        list | AnyPathType: File

    Example:
        >>> directory = 'D:/path/to/dir'
        >>> os.listdir(directory)
        ["haha.txt", "huhu1.txt", "huhu1.geojson", "hoho.txt"]
        >>>
        >>> get_file_in_dir(directory, "huhu")
        'D:/path/to/dir/huhu1.geojson'
        >>>
        >>> get_file_in_dir(directory, "huhu", extension="txt")
        'D:/path/to/dir/huhu1.txt'
        >>>
        >>> get_file_in_dir(directory, "huhu", get_list=True)
        ['D:/path/to/dir/huhu1.txt', 'D:/path/to/dir/huhu1.geojson']
        >>>
        >>> get_file_in_dir(directory, "huhu", filename_only=True, get_list=True)
        ['huhu1.txt', 'huhu1.geojson']
        >>>
        >>> get_file_in_dir(directory, "huhu", get_list=True, exact_name=True)
        []
    """
    directory = AnyPath(directory)

    # Glob pattern
    glob_pattern = (
        pattern_str if exact_name or pattern_str == "*" else "*" + pattern_str + "*"
    )

    if extension:
        if not extension.startswith("."):
            extension = "." + extension
        glob_pattern += extension

    # Search for the pattern in the directory
    file_list = list(directory.glob(glob_pattern))

    if len(file_list) == 0:
        raise FileNotFoundError(
            f"File with pattern {glob_pattern} not found in {directory}"
        )

    # Return list, file path or file name
    if get_list:
        file = file_list
    else:
        if len(file_list) > 1:
            LOGGER.warning(
                f"More than one file corresponding to the pattern {glob_pattern} has been found here {directory}. "
                f"Only the first item will be returned."
            )
        file = file_list[0]
        if filename_only:
            file = file.name

    return file


def is_writable(dir_path: AnyPathStrType):
    """
    Determine whether the directory is writeable or not.

    Args:
        dir_path (AnyPathStrType): Directory path

    Returns:
        bool: True if the directory is writable
    """
    try:
        # Try to write a temporary file in the given directory, if success, return true
        with tempfile.TemporaryFile(dir=str(dir_path)):
            pass
    except (OSError, FileNotFoundError) as e:
        if e.errno in [
            errno.EACCES,
            errno.EEXIST,
            errno.EROFS,
            errno.ENOENT,
            errno.EINVAL,
        ]:  # 2, 13, 17, 30, 22
            return False
        else:  # pragma: no cover
            e.filename = str(dir_path)
            raise e
    return True


def is_cloud_path(path: AnyPathStrType):
    """
    Determine whether the path corresponds to a file stored on the cloud or not.

    Args:
        path (AnyPathStrType): File path

    Returns:
        bool: True if the file is store on the cloud.
    """
    try:
        from cloudpathlib import CloudPath

        return isinstance(AnyPath(path), CloudPath)
    except Exception:
        return False


def is_path(path: Any) -> bool:
    """
    Determine whether the path corresponds to a file stored on the cloud or not.

    Args:
        path (AnyPathStrType): File path

    Returns:
        bool: True if the file is store on the cloud.
    """
    from pathlib import Path

    from cloudpathlib import CloudPath

    return isinstance(path, (str, Path, CloudPath))


# -----------------------------------------------------------------------------
# Deprecated archive functions, moved to the 'archives' module
# -----------------------------------------------------------------------------


@misc.deprecate(
    removal_version=Version("2.1.0"),
    details="Use 'archives.get_archived_file_list' instead.",
)
def get_archived_file_list(archive_path: AnyPathStrType) -> list:
    """
    Get the list of all the files contained in an archive.
    Only works with .zip and .tar files.

    Moved to :func:`sertit.archives.get_archived_file_list`.
    """
    return archives.get_archived_file_list(archive_path)


@misc.deprecate(
    removal_version=Version("2.1.0"),
    details="Use 'archives.get_archived_path' instead.",
)
def get_archived_path(
    archive_path: AnyPathStrType,
    regex: str,
    as_list: bool = False,
    case_sensitive: bool = False,
    file_list: list = None,
    **kwargs,
) -> list | AnyPathType:
    """
    Get archived files path from inside the archive.
    Only works with .zip and .tar files.

    Moved to :func:`sertit.archives.get_archived_path`.
    """
    return archives.get_archived_path(
        archive_path,
        regex,
        as_list,
        case_sensitive=case_sensitive,
        file_list=file_list,
        **kwargs,
    )


@misc.deprecate(
    removal_version=Version("2.1.0"),
    details="Use 'archives.get_archived_rio_path' instead.",
)
def get_archived_rio_path(
    archive_path: AnyPathStrType,
    regex: str,
    as_list: bool = False,
    file_list: list = None,
    **kwargs,
) -> list | AnyPathType:
    """
    Get archived file path from inside the archive, to be read with rasterio.

    Moved to :func:`sertit.archives.get_archived_rio_path`.
    """
    return archives.get_archived_rio_path(
        archive_path, regex, as_list, file_list=file_list, **kwargs
    )
