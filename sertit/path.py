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
import re
import tarfile
import tempfile
import zipfile
from typing import Any

from sertit import AnyPath
from sertit.logs import SU_NAME, deprecation_warning
from sertit.types import AnyPathStrType, AnyPathType

LOGGER = logging.getLogger(SU_NAME)

REMOVED_DIR_EXTS = [".SAFE", ".SEN3", ".data"]


def get_root_path() -> AnyPathType:
    """
    Get the root path of the current disk:

    - On Linux this returns :code:`/`
    - On Windows this returns :code:`C:/` or whatever the current drive is

    Returns:
        AnyPathType: The root path

    Example:
        >>> root = get_root_path()
        >>> root.is_absolute()
        True
        >>> str(root).endswith(os.sep)
        True
    """
    return AnyPath(os.path.abspath(os.sep))


def listdir_abspath(directory: AnyPathStrType) -> list:
    """
    Get absolute path of all files in the given directory.

    It is the same function as :code:`os.listdir` but returning absolute paths.

    Args:
        directory (AnyPathStrType): Relative or absolute path to the directory to be scanned

    Returns:
        list: Absolute paths of all files in the given directory

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     folder = AnyPath(tmp)
        ...     _ = (folder / "a.txt").write_text("x")
        ...     [p.name for p in listdir_abspath(folder)]
        ['a.txt']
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

    To be used with argparse to retrieve the absolute path of a file.

    Args:
        raw_path (AnyPathStrType): Path as a string (relative or absolute)
        create (bool): Create the directory if it doesn't exist
        raise_file_not_found (bool): Raise a :code:`FileNotFoundError` if the path
            specifies a file (has an extension) that doesn't exist

    Returns:
        AnyPathType: Absolute path

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     res = to_abspath(AnyPath(tmp) / "new_dir")
        ...     print((res.is_absolute(), res.exists()))
        ...     try:
        ...         to_abspath(AnyPath(tmp) / "nope.txt")
        ...     except FileNotFoundError:
        ...         print("raised")
        ...
        (True, True)
        raised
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
        AnyPathType: Relative path

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     file_path = AnyPath(tmp) / "sub" / "file.txt"
        ...     rel = real_rel_path(file_path, tmp)
        ...     (rel.is_absolute(), list(rel.parts))
        (False, ['sub', 'file.txt'])
    """
    raw_path = AnyPath(raw_path)
    start = AnyPath(start)
    if not is_cloud_path(raw_path) and not is_cloud_path(start):
        rel_path = AnyPath(os.path.relpath(raw_path.parent, start), raw_path.name)
    else:
        rel_path = raw_path

    return rel_path


def get_archived_file_list(archive_path: AnyPathStrType) -> list:
    """
    Get the list of all the files contained in an archive.
    Only works with .zip and .tar files.

    Args:
        archive_path (AnyPathStrType): Archive path

    Returns:
        list: All files contained in the given archive

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     arch_path = AnyPath(tmp) / "zip.zip"
        ...     with zipfile.ZipFile(arch_path, "w") as z:
        ...         _ = z.writestr("file_1.txt", "x")
        ...         _ = z.writestr("file_2.tif", "x")
        ...     get_archived_file_list(arch_path)
        ['file_1.txt', 'file_2.tif']
    """
    archive_path = AnyPath(archive_path)
    if archive_path.suffix == ".zip":
        try:
            with zipfile.ZipFile(archive_path) as zip_ds:
                file_list = [f.filename for f in zip_ds.filelist]
        except zipfile.BadZipFile as ex:  # pragma: no cover
            raise zipfile.BadZipFile(
                f"Impossible to open archive: {archive_path}"
            ) from ex
    else:
        try:
            with tarfile.open(archive_path) as tar_ds:
                tar_mb = tar_ds.getmembers()
                file_list = [mb.name for mb in tar_mb]
        except tarfile.ReadError as ex:  # pragma: no cover
            raise tarfile.ReadError(
                f"Impossible to open archive: {archive_path}"
            ) from ex

    return file_list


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

    .. WARNING::
        If :code:`as_list` is :code:`False`, it will only return the first file matched !

    You can use this `site <https://regexr.com/>`_ to build your regex.

    Args:
        archive_path (AnyPathStrType): Archive path
        regex (str): File regex (used by re) as it can be found in the getmembers() list
        as_list (bool): If true, returns a list (including all found files). If false, returns only the first match
        case_sensitive (bool): If true, the regex is case-sensitive.
        file_list (list): List of files to get archived from. Optional, if not given it will be re-computed.

    Returns:
        list | AnyPathType: Path from inside the zipfile

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     arch_path = AnyPath(tmp) / "zip.zip"
        ...     with zipfile.ZipFile(arch_path, "w") as z:
        ...         _ = z.writestr("dir/filename.tif", "x")
        ...     get_archived_path(arch_path, ".*filename.tif")  # Use .* for any character
        'dir/filename.tif'
    """
    # Get file list
    archive_path = AnyPath(archive_path)

    # Offer the ability to give the file list directly, as this operation is expensive when done with large archives stored on the cloud
    if file_list is None:
        file_list = get_archived_file_list(archive_path)

    # Search for file
    re_rgx = re.compile(regex) if case_sensitive else re.compile(regex, re.IGNORECASE)
    archived_band_paths = list(filter(re_rgx.match, file_list))
    if not archived_band_paths:
        raise FileNotFoundError(
            f"Impossible to find file {regex} in {get_filename(archive_path)}"
        )

    # Convert to str if needed
    if not as_list:
        archived_band_paths = archived_band_paths[0]

    return archived_band_paths


def get_archived_rio_path(
    archive_path: AnyPathStrType,
    regex: str,
    as_list: bool = False,
    file_list: list = None,
    **kwargs,
) -> list | AnyPathType:
    """
    Get archived file path from inside the archive, to be read with rasterio:

    - :code:`zip+file://{zip_path}!{file_name}`
    - :code:`tar+file://{tar_path}!{file_name}`


    See `here <https://rasterio.readthedocs.io/en/latest/topics/datasets.html?highlight=zip#dataset-identifiers>`_
    for more information.

    .. WARNING::
        It won't be readable by pandas, geopandas or xmltree!

    .. WARNING::
        If :code:`as_list` is :code:`False`, it will only return the first file matched !

    You can use this `site <https://regexr.com/>`_ to build your regex.

    Args:
        archive_path (AnyPathStrType): Archive path
        regex (str): File regex (used by re) as it can be found in the getmembers() list
        as_list (bool): If true, returns a list (including all found files). If false, returns only the first match
        file_list (list): List of files contained in the archive. Optional, if not given it will be re-computed.

    Returns:
        list | AnyPathType: Band path that can be read by rasterio

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     arch_path = AnyPath(tmp) / "output.zip"
        ...     with zipfile.ZipFile(arch_path, "w") as z:
        ...         _ = z.writestr("dir/filename.tif", "x")
        ...     p = get_archived_rio_path(arch_path, ".*filename.tif")
        ...     (p.startswith("/vsizip/"), p.endswith("dir/filename.tif"))
        (True, True)
    """
    archive_path = AnyPath(archive_path)
    ext = get_ext(archive_path)

    if ext.split(".")[-1] in ["tar", "zip"]:
        prefix = archive_path.suffix[-3:]
    elif ext == ".tar.gz":
        raise TypeError(
            ".tar.gz files are too slow to be read from inside the archive. Please extract them instead."
        )
    else:
        raise TypeError("Only .zip and .tar files can be read from inside its archive.")

    # Search for file
    archived_band_paths = get_archived_path(
        archive_path, regex=regex, as_list=True, file_list=file_list
    )

    # Convert to rio path
    if is_cloud_path(archive_path):
        archived_band_paths = [
            f"{prefix}+file+{archive_path}!{path}" for path in archived_band_paths
        ]
    else:
        # archived_band_paths = [
        #     f"{prefix}+file://{archive_path}!{path}" for path in archived_band_paths
        # ]
        archived_band_paths = [
            f"/vsi{prefix}/{archive_path}/{path}" for path in archived_band_paths
        ]

    # Convert to str if needed
    if not as_list:
        archived_band_paths = archived_band_paths[0]

    return archived_band_paths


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
        >>> file_path = 'filename.zip'
        >>> get_filename(file_path)
        'filename'

        >>> file_path = 'HLS.L30.T42RVR.2022240T055634.v2.0.B01.tif'
        >>> get_filename(file_path)
        'HLS.L30.T42RVR.2022240T055634.v2.0.B01'

        >>> file_path = 'S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE.SAFE.zip'
        >>> get_filename(file_path)
        'S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE'

        >>> folder_path = 'S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE.SAFE'
        >>> get_filename(folder_path)
        'S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE'

        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     folder = base / "HLS.L30.T42RVR.2022240T055634.v2.0"
        ...     folder.mkdir()
        ...     print(get_filename(folder))  # Existing folder: the trailing '.0' is kept
        ...     print(get_filename(base / "HLS.L30.T42RVR.2022240T055634.v9.0"))  # If not existing...
        ...
        HLS.L30.T42RVR.2022240T055634.v2.0
        HLS.L30.T42RVR.2022240T055634.v9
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

    Example:
        >>> path = 'filename.zip'
        >>> get_ext(path)
        '.zip'

        >>> get_ext(path, start_with_point=False)
        'zip'

        >>> get_ext('filename.tar.gz')
        '.tar.gz'

        >>> get_ext('S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE.SAFE.zip')
        '.zip'

        >>> get_ext('S1A_IW_GRDH_1SDV_20260523T071052_20260523T071117_064641_082495_04CE.SAFE')
        '.SAFE'

        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     base = AnyPath(tmp)
        ...     folder = base / "HLS.L30.T42RVR.2022240T055634.v2.0"
        ...     folder.mkdir()
        ...     print(get_ext(folder))  # Existing folder: the trailing '.0' is not an extension
        ...     print(get_ext(folder, curate_dir_extensions=False))
        ...     print(get_ext(base / "HLS.L30.T42RVR.2022240T055634.v9.0"))  # If not existing...
        ...
        <BLANKLINE>
        .0
        .0

        >>> get_ext('HLS.L30.T42RVR.2022240T055634.v2.0.B01.tif')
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
        list | AnyPathType: Matching file(s)

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     root_path = AnyPath(tmp)
        ...     for sub in ("dir1", "dir2"):
        ...         (root_path / sub).mkdir()
        ...         _ = (root_path / sub / "huhu.txt").write_text("x")
        ...     _ = (root_path / "dir1" / "haha.txt").write_text("x")
        ...     names = sorted(p.name for p in find_files("huhu.txt", root_path))
        ...
        >>> names
        ['huhu.txt', 'huhu.txt']
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     root_path = AnyPath(tmp)
        ...     (root_path / "dir1").mkdir()
        ...     _ = (root_path / "dir1" / "huhu.txt").write_text("x")
        ...     res = find_files("huhu.txt", root_path, max_nof_files=1, get_as_str=True)
        ...     (isinstance(res, AnyPath), res.name)
        (True, 'huhu.txt')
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
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     directory = AnyPath(tmp)
        ...     for f in ("haha.txt", "huhu1.txt", "huhu1.geojson", "hoho.txt"):
        ...         _ = (directory / f).write_text("x")
        ...     print(get_file_in_dir(directory, "huhu", extension="txt").name)
        ...     print([p.name for p in sorted(get_file_in_dir(directory, "huhu", get_list=True))])
        ...     print([p.name for p in sorted(get_file_in_dir(directory, "huhu", filename_only=True, get_list=True))])
        ...     try:
        ...         get_file_in_dir(directory, "huhu", get_list=True, exact_name=True)
        ...     except FileNotFoundError:
        ...         print("raised")
        ...
        huhu1.txt
        ['huhu1.geojson', 'huhu1.txt']
        ['huhu1.geojson', 'huhu1.txt']
        raised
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


def is_writable(dir_path: AnyPathStrType) -> bool:
    """
    Determine whether the directory is writable or not.

    Args:
        dir_path (AnyPathStrType): Directory path

    Returns:
        bool: True if the directory is writable

    Example:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     is_writable(AnyPath(tmp))
        True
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


def is_cloud_path(path: AnyPathStrType) -> bool:
    """
    Determine whether the path corresponds to a file stored on the cloud or not.

    Args:
        path (AnyPathStrType): File path

    Returns:
        bool: True if the file is stored on the cloud.

    Example:
        >>> is_cloud_path("some/local/file.txt")
        False
    """
    try:
        from cloudpathlib import CloudPath

        return isinstance(AnyPath(path), CloudPath)
    except Exception:
        return False


def is_path(path: Any) -> bool:
    """
    Determine whether the given object is a valid path (a string, a :code:`pathlib.Path` or a :code:`CloudPath`).

    Args:
        path (Any): Object to check

    Returns:
        bool: True if the object is a path.

    Example:
        >>> is_path("some/local/file.txt")
        True
        >>> is_path(42)
        False
    """
    from pathlib import Path

    from cloudpathlib import CloudPath

    return isinstance(path, (str, Path, CloudPath))
