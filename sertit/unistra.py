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
"""
Unistra tools
"""

from __future__ import annotations

import configparser
import logging
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sertit import AnyPath, s3
from sertit.logs import SU_NAME, deprecation_warning
from sertit.s3 import USE_S3_STORAGE, temp_s3

if TYPE_CHECKING:
    from sertit.types import AnyPathType

LOGGER = logging.getLogger(SU_NAME)

UNISTRA_S3_ENDPOINT = "s3.unistra.fr"
"""
Unistra S3 compatible storage endpoint: s3.unistra.fr
"""


def s3_env(*args, **kwargs):
    """
    Create Unistra's S3 compatible storage environment.

    This function searches for the S3 configuration in many places.
    It applies a precedence between the configuration variables, which might be useful:
    from least to greatest (the last listed variables override all the others):

    1. AWS profile
    2. AWS environment variable

    The "unistra" profile is first read from X:/SI/Secrets/AWS/config and X:/SI/Secrets/AWS/credentials.
    If these files do not exist, it falls back to the local files $USER/.aws/config and $USER/.aws/credentials.

    You can use the ready-to-use environments provided by Sertit, or ask for S3 credentials.

    Args:
        *args: Unused
        **kwargs: Arguments passed to :code:`sertit.s3.s3_env`

    Returns:
        Callable: Decorated function

    Example:
        >>> from sertit.unistra import s3_env
        >>> @s3_env
        ... def is_readable(path: str):
        ...     import rasterio
        ...     with rasterio.open(path) as src:
        ...         return src.count > 0
        >>> is_readable("s3://sertit-geodatastore/GLOBAL/COPDEM_30m/COPDEM_30m.vrt")
        True
    """
    _set_aws_file_path()
    use_s3 = kwargs.pop("use_s3_env_var", USE_S3_STORAGE)
    extra_args = _use_unistra_profile_if_existing()
    extra_args["endpoint"] = UNISTRA_S3_ENDPOINT
    return s3.s3_env(use_s3_env_var=use_s3, **extra_args)(*args, **kwargs)


def s3_storage_options(**kwargs) -> dict[str, Any]:
    """
    Build s3fs-style storage options from sertit's S3 configuration, with Unistra's endpoint by default.

    Precedence, least to greatest: defaults, given arguments, AWS environment
    variables (:code:`AWS_ACCESS_KEY_ID`, ...).
    Cloud paths carry these options, nothing is set globally. Works with s3fs
    alone, no geo extras needed. Keys without a value are omitted, except
    :code:`anon` (defaults to :code:`False`).

    Args:
        **kwargs: endpoint, profile_name, requester_pays, no_sign_request,
            aws_access_key_id, aws_secret_access_key, aws_session_token

    Returns:
        dict: s3fs-style storage options (:code:`endpoint_url`, :code:`key`,
            :code:`secret`, :code:`token`, :code:`anon`, :code:`requester_pays`,
            :code:`profile`)

    Example:
        >>> from sertit import AnyPath
        >>> from sertit.unistra import s3_storage_options
        >>> pth = AnyPath("s3://sertit-utils/data/key.tif", **s3_storage_options())  # doctest: +SKIP
    """
    extra_args = _use_unistra_profile_if_existing()
    endpoint = kwargs.pop("endpoint", UNISTRA_S3_ENDPOINT)
    extra_args.update(kwargs)  # given arguments win over the auto-detected profile
    return s3.s3_storage_options(endpoint=endpoint, **extra_args)


@contextmanager
def unistra_s3() -> Generator[None]:
    """
    Initialize a temporary S3 environment, as a context manager, with the Unistra endpoint

    This function searches for the S3 configuration in many places.
    It applies a precedence between the configuration variables, which might be useful:
    from least to greatest (the last listed variables override all the others):

    1. AWS profile "unistra"
    2. AWS environment variable

    The "unistra" profile is first read from X:/SI/Secrets/AWS/config and X:/SI/Secrets/AWS/credentials.
    If these files do not exist, it falls back to the local files $USER/.aws/config and $USER/.aws/credentials.

    You can use the ready-to-use environments provided by Sertit, or ask for S3 credentials.

    Yields:
        None

    Example:
        >>> from sertit.unistra import unistra_s3
        >>> def is_readable(path: str):
        ...     with unistra_s3():
        ...         import rasterio
        ...         with rasterio.open(path) as src:
        ...             return src.count > 0
        >>> is_readable("s3://sertit-geodatastore/GLOBAL/COPDEM_30m/COPDEM_30m.vrt")
        True
    """
    _set_aws_file_path()
    try:
        extra_args = _use_unistra_profile_if_existing()
        extra_args["endpoint"] = UNISTRA_S3_ENDPOINT
        with temp_s3(**extra_args):
            yield
    finally:
        pass


def define_s3_client():
    """
    Define Unistra's S3 client. Deprecated no-op kept for sertit 1.x compatibility:
    it only warns, it does nothing.

    Since sertit 2.0 nothing is configured globally anymore: use :func:`s3_env` or
    :func:`unistra_s3` scopes, which export the resolved Unistra configuration as
    :code:`AWS_*` environment variables, or attach
    :func:`sertit.s3.s3_storage_options` to the cloud paths.

    Returns:
        None

    """
    deprecation_warning(
        "define_s3_client is deprecated and does nothing since sertit 2.0: cloud paths"
        " are not configured globally anymore. Use unistra's s3_env or unistra_s3"
        " scopes, or attach s3_storage_options() to the cloud paths."
    )
    return None


def get_geodatastore() -> AnyPathType:
    """
    Get the database directory.

    If :any:`USE_S3_STORAGE` is set to ``1``, this function returns ``AnyPath("s3://sertit-geodatastore")``.

    Otherwise, it returns:

    * ``AnyPath("//ds2/database02/BASES_DE_DONNEES")`` if the code is running on Windows
    * ``AnyPath("/home/ds2_db2/BASES_DE_DONNEES")`` if the code is running in a Docker container

    Returns:
        AnyPath: The database directory

    Example:
        >>> from sertit.unistra import get_geodatastore
        >>> print(get_geodatastore())
        s3://sertit-geodatastore
    """
    if int(os.getenv(s3.USE_S3_STORAGE, 0)):
        # Point the AWS config/credentials files to the X: secrets when present,
        # so the profile lookup below resolves the same credentials as s3fs
        _set_aws_file_path()
        return AnyPath(
            "s3://sertit-geodatastore",
            **s3_storage_options(),
        )
    else:
        try:
            db_dir = AnyPath(get_db2_path(), "BASES_DE_DONNEES")
        except NotADirectoryError:  # pragma: no cover
            db_dir = AnyPath("/home", "ds2_db2", "BASES_DE_DONNEES")

        if not db_dir.is_dir():  # pragma: no cover
            raise NotADirectoryError("Impossible to open database directory !")

    return AnyPath(db_dir)


def does_unistra_profile_exist() -> bool:
    """
    This function checks if the "unistra" AWS profile exists.

    Returns:
        bool: True if the "unistra" AWS profile is present on the machine, False otherwise

    """
    config = configparser.ConfigParser()
    default_credentials_path = Path.home() / ".aws" / "credentials"
    credentials_path = AnyPath(
        os.getenv("AWS_SHARED_CREDENTIALS_FILE", str(default_credentials_path))
    )
    if not credentials_path.exists():
        return False
    else:  # pragma: no cover
        config.read(str(credentials_path))
        return "unistra" in config.sections()


def _use_unistra_profile_if_existing() -> dict:
    """
    Return the "unistra" profile argument if the profile exists, else an empty dict.
    """
    return {"profile_name": "unistra"} if does_unistra_profile_exist() else {}


def _set_aws_file_path() -> None:
    """
    This function sets the AWS config and credentials filepaths,
    inside the X: network drive (X:/SI/Secrets/AWS), if they exist.

    Returns:
        None

    """
    config_file = AnyPath("X:") / "SI" / "Secrets" / "AWS" / "config"
    credentials_file = AnyPath("X:") / "SI" / "Secrets" / "AWS" / "credentials"
    if config_file.exists():
        os.environ["AWS_CONFIG_FILE"] = str(config_file)
    if credentials_file.exists():
        os.environ["AWS_SHARED_CREDENTIALS_FILE"] = str(credentials_file)


def get_mnt_path() -> str:
    """
    Return the mounting directory :code:`/mnt`.

    Warning:
        This won't work on Windows!

    Returns:
        str: Mounting directory

    Example:
        >>> get_mnt_path()
        '/mnt'
    """
    return r"/mnt"


def _get_db_path(db_nb=2) -> str:
    """
    Returns the DS2 database0x path.

    - :code:`/mnt/ds2_db{db_nb}` when mounted (e.g. in Docker)

    Args:
        db_nb (int): Database number
    """
    db_path = f"{get_mnt_path()}/ds2_db{db_nb}"

    if not os.path.isdir(db_path):  # pragma: no cover
        raise NotADirectoryError(f"Impossible to open {db_path}!")
    return db_path


def get_db2_path() -> str:
    """
    Returns the DS2 database02 path.

    - :code:`/mnt/ds2_db2` when mounted (docker...)

    Returns:
        str: Mounted directory

    Example:
        >>> get_db2_path()
        '/mnt/ds2_db2'
    """
    return _get_db_path(2)


def get_db3_path() -> str:
    """
    Returns the DS2 database03 path.

    - :code:`/mnt/ds2_db3` when mounted (docker...)

    Returns:
        str: Mounted directory

    Example:
        >>> get_db3_path()
        '/mnt/ds2_db3'
    """
    return _get_db_path(3)
