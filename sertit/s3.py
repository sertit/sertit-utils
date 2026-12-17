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
S3 tools
"""

import logging
import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any

import s3fs

from sertit import utils
from sertit.logs import SU_NAME, deprecation_warning
from sertit.types import AnyPathStrType

LOGGER = logging.getLogger(SU_NAME)

AWS_ACCESS_KEY_ID = "AWS_ACCESS_KEY_ID"
"""
Environment variable linked to AWS Access Key ID.
"""

AWS_SECRET_ACCESS_KEY = "AWS_SECRET_ACCESS_KEY"
"""
Environment variable linked to AWS Secret Access Key.
"""

AWS_S3_ENDPOINT = "AWS_S3_ENDPOINT"
"""
Environment variable linked to AWS endpoint.
"""

USE_S3_STORAGE = "USE_S3_STORAGE"
"""
Environment variable created to use Unistra's S3 bucket.
"""


@utils.requires(("rasterio", "geo"))
def in_house_s3_configs():
    """
    This function declares in-house S3 configurations for rasterio, pyogrio and s3fs.

    You can control how rasterio, pyogrio and s3fs connect to the S3 server
    by changing the input configurations below.
    Then, the configurations are translated for each library into their own configuration system.

    To get more information, read the docstring of the function :code:`args_dict`.

    Returns:
        dict: S3 configurations for rasterio, pyogrio and s3fs

    """
    import rasterio

    args_rasterio_env = rasterio.env.getenv() if rasterio.env.hasenv() else {}
    args_rasterio_l = [
        {"kwargs": "profile_name"},
        {"name": "AWS_S3_ENDPOINT", "kwargs": "endpoint", "env": "AWS_S3_ENDPOINT"},
        {"name": "AWS_ENDPOINT_URL", "kwargs": "endpoint", "env": "AWS_ENDPOINT_URL"},
        {"name": "CPL_AWS_CREDENTIALS_FILE", "env": "AWS_SHARED_CREDENTIALS_FILE"},
        {"name": "AWS_CONFIG_FILE", "env": "AWS_CONFIG_FILE"},
        {
            "name": "CPL_CURL_VERBOSE",
            "default": args_rasterio_env.get("CPL_CURL_VERBOSE", False),
        },
        {
            "name": "GDAL_DISABLE_READDIR_ON_OPEN",
            "default": args_rasterio_env.get("GDAL_DISABLE_READDIR_ON_OPEN", False),
        },
        {"name": "AWS_NO_SIGN_REQUEST", "kwargs": "no_sign_request"},
        {"name": "AWS_REQUEST_PAYER", "kwargs": "requester_pays"},
    ]

    args_pyogrio_l = [
        {"name": "AWS_PROFILE", "kwargs": "profile_name", "env": "AWS_PROFILE"},
        {"name": "AWS_S3_ENDPOINT", "kwargs": "endpoint", "env": "AWS_S3_ENDPOINT"},
        {"name": "AWS_ENDPOINT_URL", "kwargs": "endpoint", "env": "AWS_ENDPOINT_URL"},
        {"name": "CPL_AWS_CREDENTIALS_FILE", "env": "AWS_SHARED_CREDENTIALS_FILE"},
        {"name": "AWS_CONFIG_FILE", "env": "AWS_CONFIG_FILE"},
        {"name": "AWS_NO_SIGN_REQUEST", "kwargs": "no_sign_request"},
        {"name": "AWS_REQUEST_PAYER", "kwargs": "requester_pays"},
    ]

    return {
        "s3fs": _s3fs_configs(),
        "pyogrio": args_pyogrio_l,
        "rasterio": args_rasterio_l,
    }


def _s3fs_configs() -> list[dict[str, Any]]:
    """
    Declare the in-house S3 configuration for s3fs.

    Base-safe: only s3fs is needed, unlike the rasterio and pyogrio
    configurations of :func:`in_house_s3_configs`.

    Returns:
        list[dict]: S3 configurations for s3fs

    """
    return [
        {
            "name": "endpoint_url",
            "kwargs": "endpoint",
            "env": "AWS_ENDPOINT_URL",
            "prefix": "https://",
        },
        # Environment variables are taken into order, so AWS_S3_ENDPOINT overrides AWS_ENDPOINT_URL
        # This is the wanted behaviour
        {
            "name": "endpoint_url",
            "kwargs": "endpoint",
            "env": "AWS_S3_ENDPOINT",
            "prefix": "https://",
        },
        {"name": "key", "kwargs": "aws_access_key_id", "env": "AWS_ACCESS_KEY_ID"},
        {
            "name": "secret",
            "kwargs": "aws_secret_access_key",
            "env": "AWS_SECRET_ACCESS_KEY",
        },
        {"kwargs": "requester_pays"},
        {"name": "anon", "kwargs": "no_sign_request", "default": False},
        # s3fs expects "profile", not "profile_name" (silently ignored otherwise)
        {"name": "profile", "kwargs": "profile_name", "env": "AWS_S3_PROFILE"},
        {"name": "token", "kwargs": "aws_session_token"},
    ]


def s3_storage_options(**kwargs) -> dict[str, Any]:
    """
    Build s3fs-style storage options from sertit's S3 configuration.

    Precedence, least to greatest: defaults, given arguments, AWS environment
    variables (:code:`AWS_S3_ENDPOINT`, :code:`AWS_ACCESS_KEY_ID`, ...).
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
        >>> from sertit.s3 import s3_storage_options
        >>> pth = AnyPath("s3://bucket/key.tif", **s3_storage_options())  # doctest: +SKIP
    """
    return args_dict(_s3fs_configs(), kwargs)


# sertit's s3fs arguments mapped to botocore's standard environment variables,
# exported by s3_env/temp_s3 so bare cloud paths resolve the same configuration
_S3FS_TO_BOTOCORE_ENV = {
    "endpoint_url": "AWS_ENDPOINT_URL",
    "key": "AWS_ACCESS_KEY_ID",
    "secret": "AWS_SECRET_ACCESS_KEY",
    "token": "AWS_SESSION_TOKEN",
    "profile": "AWS_PROFILE",
}


def _botocore_env_from_s3fs(args_s3fs: dict[str, Any]) -> dict[str, str]:
    """
    Map resolved s3fs arguments to botocore's standard environment variables.

    :func:`s3_env` and :func:`temp_s3` export them within their scope, so bare
    cloud paths (without storage options) resolve sertit's configuration through
    botocore's own chain. Anonymous access has no standard variable: with
    :code:`no_sign_request`, cloud paths must carry their options explicitly
    (see :func:`s3_storage_options`).

    Exported variables override pre-existing ones for the scope duration and
    are restored on exit; only filesystems created within the scope pick them up.

    Args:
        args_s3fs (dict): Resolved s3fs arguments (the :code:`"s3fs"` key of
            :func:`s3_args`)

    Returns:
        dict: botocore standard environment variables to set within the scope

    """
    if args_s3fs.get("anon", False):
        return {}
    env = {
        env_name: str(args_s3fs[arg_name])
        for arg_name, env_name in _S3FS_TO_BOTOCORE_ENV.items()
        if args_s3fs.get(arg_name)
    }
    if args_s3fs.get("requester_pays"):
        env["AWS_REQUEST_PAYER"] = "requester"
    return env


@utils.requires(("rasterio", "geo"), ("pyogrio", "geo"))
def s3_env(*args, **kwargs):
    """
    Decorator creating an S3-compatible storage environment for the decorated function.
    You need to set the endpoint URL if you use S3-compatible storage,
    since GDAL/Rasterio does not read the endpoint URL from the configuration file.

    This function searches for the S3 configuration in many places.
    It applies a precedence between the configuration variables, which might be useful:
    from least to greatest (the last listed variables override all the others):

    1. AWS profile
    2. Given arguments
    3. AWS environment variable

    The resolved configuration is also exported as botocore's standard
    environment variables (AWS_ENDPOINT_URL, credentials, AWS_PROFILE) within
    the decorated call, so bare cloud paths work through botocore's own chain.
    The arguments are resolved when the decorator is applied, not at each call.

    Args:
        **kwargs: Arguments passed to :code:`s3_args`

    Returns:
        Callable: Decorated function

    Example:
        >>> from sertit.s3 import s3_env
        >>> @s3_env(endpoint="s3.unistra.fr")
        ... def is_readable(path: str):
        ...     import rasterio
        ...     with rasterio.open(path) as src:
        ...         return src.count > 0
        >>> is_readable("s3://sertit-geodatastore/GLOBAL/COPDEM_30m/COPDEM_30m.vrt")
        True
    """
    import rasterio
    from pyogrio import get_gdal_config_option, set_gdal_config_options

    use_s3 = kwargs.get("use_s3_env_var", USE_S3_STORAGE)
    args = s3_args(*args, **kwargs)
    args_rasterio = args["rasterio"]
    args_pyogrio = args["pyogrio"]
    args_s3fs = args["s3fs"]

    def decorator(function):
        @wraps(function)
        def s3_env_wrapper(*_args, **_kwargs):
            """S3 environment wrapper"""
            if int(os.getenv(use_s3, 1)):
                # Build the S3 filesystem for S3 paths
                define_s3_filesystem(**kwargs)
                os.environ[use_s3] = "1"
                LOGGER.info("Using S3 files")
                # Save and restore GDAL config options (None values clear them)
                prev_gdal = {k: get_gdal_config_option(k) for k in args_pyogrio}
                bridged_env = _botocore_env_from_s3fs(args_s3fs)
                prev_env = {k: os.environ.get(k) for k in bridged_env}
                set_gdal_config_options(args_pyogrio)
                try:
                    with rasterio.Env(**args_rasterio):
                        # After rasterio.Env on purpose: it snapshots os.environ
                        # and would reinstate these keys in the GDAL config on exit
                        os.environ.update(bridged_env)
                        return function(*_args, **_kwargs)
                finally:
                    # Restore env: keep any pre-existing values instead of
                    # deleting them
                    for k, v in prev_env.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
                    set_gdal_config_options(prev_gdal)
                    if bridged_env:
                        # Bare filesystems created within the scope may be
                        # cached with the bridged configuration
                        s3fs.S3FileSystem.clear_instance_cache()

            else:
                os.environ[use_s3] = "0"
                LOGGER.info("Using on disk files")
                return function(*_args, **_kwargs)

        return s3_env_wrapper

    return decorator


@utils.requires(("rasterio", "geo"), ("pyogrio", "geo"))
@contextmanager
def temp_s3(
    endpoint: str | None = None,
    profile_name: str | None = None,
    requester_pays: bool = False,
    no_sign_request: bool = False,
    **kwargs,
) -> Generator[None]:
    """
    Initialize a temporary S3 environment, as a context manager.
    You need to set the endpoint URL if you use S3-compatible storage,
    since GDAL/Rasterio does not read the endpoint URL from the configuration file.

    This function searches for the S3 configuration in many places.
    It applies a precedence between the configuration variables, which might be useful:
    from least to greatest (the last listed variables override all the others):

    1. AWS profile
    2. Given arguments
    3. AWS environment variable

    Args:
        endpoint (str): The S3 endpoint, in the form s3.yourdomain.com
        profile_name (str): The name of your AWS profile
        requester_pays (bool): True if the endpoint uses "requester pays"
        no_sign_request (bool): True if the endpoint is in open access
        **kwargs: Other arguments passed to :code:`s3_args`

    Yields:
        s3fs.S3FileSystem: The S3 filesystem, registered in the fsspec cache

    Example:
        >>> from sertit.s3 import temp_s3
        >>> def is_readable(path: str):
        ...     with temp_s3(endpoint="s3.unistra.fr"):
        ...         import rasterio
        ...         with rasterio.open(path) as src:
        ...             return src.count > 0
        >>> is_readable("s3://sertit-geodatastore/GLOBAL/COPDEM_30m/COPDEM_30m.vrt")
        True
    """
    import rasterio
    from pyogrio import get_gdal_config_option, set_gdal_config_options

    kwargs_cp = kwargs.copy()
    kwargs_cp["endpoint"] = endpoint
    kwargs_cp["profile_name"] = profile_name
    kwargs_cp["requester_pays"] = requester_pays
    kwargs_cp["no_sign_request"] = no_sign_request
    args = s3_args(**kwargs_cp)
    args_rasterio = args["rasterio"]
    args_pyogrio = args["pyogrio"]

    env_keys = {}
    if no_sign_request:
        env_keys["AWS_NO_SIGN_REQUEST"] = "YES"
    if requester_pays:
        env_keys["AWS_REQUEST_PAYER"] = "requester"
    env_keys.update(_botocore_env_from_s3fs(args["s3fs"]))

    # Save pre-existing values so they are restored (not deleted) on exit
    prev_env = {k: os.environ.get(k) for k in env_keys}
    prev_gdal = {k: get_gdal_config_option(k) for k in args_pyogrio}

    # Build the S3 filesystem for S3 paths
    try:
        set_gdal_config_options(args_pyogrio)
        with rasterio.Env(**args_rasterio):
            # After rasterio.Env on purpose: it snapshots os.environ and would
            # reinstate these keys in the GDAL config on exit
            for k, v in env_keys.items():
                os.environ[k] = v
            yield define_s3_filesystem(
                endpoint=endpoint,
                profile_name=profile_name,
                requester_pays=requester_pays,
                no_sign_request=no_sign_request,
                **kwargs,
            )
    finally:
        # Restore env: keep any pre-existing values instead of deleting them
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        # Restore GDAL config options (None values clear the option)
        set_gdal_config_options(prev_gdal)
        s3fs.S3FileSystem.clear_instance_cache()


def gdal_args_from_storage_options(
    storage_options: Mapping[str, Any] | None,
) -> dict[str, str | None]:
    """
    Convert s3fs-style storage options, as carried by :code:`UPath` objects, to
    GDAL configuration options, which GDAL-based readers (pyogrio, geopandas,
    ...) use instead. Unknown options are ignored.

    Args:
        storage_options (Mapping[str, Any] | None): s3fs-style storage options

    Returns:
        dict[str, str | None]: GDAL config options, :code:`None` meaning "unset"

    Example:
        >>> gdal_args_from_storage_options({"endpoint_url": "https://s3.example.com"})
        {'AWS_S3_ENDPOINT': 's3.example.com'}
    """
    args: dict[str, str | None] = {}
    if not storage_options:
        return args

    endpoint = storage_options.get("endpoint_url")
    if endpoint:
        args["AWS_S3_ENDPOINT"] = (
            str(endpoint).removeprefix("https://").removeprefix("http://")
        )
    if storage_options.get("key"):
        args["AWS_ACCESS_KEY_ID"] = str(storage_options["key"])
    if storage_options.get("secret"):
        args["AWS_SECRET_ACCESS_KEY"] = str(storage_options["secret"])
    if storage_options.get("token"):
        args["AWS_SESSION_TOKEN"] = str(storage_options["token"])
    if "anon" in storage_options:
        args["AWS_NO_SIGN_REQUEST"] = "YES" if storage_options["anon"] else "NO"
    if "requester_pays" in storage_options:
        args["AWS_REQUEST_PAYER"] = (
            "requester" if storage_options["requester_pays"] else None
        )
    profile = storage_options.get("profile") or storage_options.get("profile_name")
    if profile:
        args["AWS_PROFILE"] = str(profile)

    return args


@utils.requires(("rasterio", "geo"), ("pyogrio", "geo"))
@contextmanager
def temp_gdal_config(
    storage_options: Mapping[str, Any] | None = None,
    **kwargs,
) -> Generator[dict[str, Any]]:
    """
    Initialize a temporary GDAL configuration environment, as a context manager.

    GDAL configuration options are process-global. This context manager applies
    sertit's S3 settings (see :func:`s3_args`), overridden by the storage options
    each :code:`UPath` carries, and restores the previous values on exit:
    sequential reads from several endpoints with different credentials each get
    their own configuration. Concurrent threads still race on the global config,
    which is fine for eager reads, as vector reads are.

    Args:
        storage_options (Mapping[str, Any] | None): Per-path s3fs-style storage
            options overriding sertit's settings
        **kwargs: Other arguments passed to :func:`s3_args` for the base settings

    Yields:
        dict: The applied GDAL config options

    Example:
        >>> from sertit import AnyPath
        >>> pth = AnyPath("s3://bucket/aoi.shp", endpoint_url="https://s3.example.com")
        >>> with temp_gdal_config(pth.storage_options):  # doctest: +SKIP
        ...     import geopandas
        ...     geopandas.read_file(str(pth))
    """
    from pyogrio import get_gdal_config_option, set_gdal_config_options

    applied = {
        **s3_args(**kwargs)["pyogrio"],
        **gdal_args_from_storage_options(storage_options),
    }
    # Save current values so they are restored on exit (None values clear the option)
    previous = {name: get_gdal_config_option(name) for name in applied}

    set_gdal_config_options(applied)
    try:
        yield applied
    finally:
        set_gdal_config_options(previous)


def define_s3_filesystem(
    endpoint=None,
    profile_name=None,
    requester_pays: bool = False,
    no_sign_request: bool = False,
    **kwargs,
):
    """
    Build the S3 filesystem from the resolved configuration.

    Public counterpart of the deprecated :func:`define_s3_client`, without its
    warning; :func:`s3_env` and :func:`temp_s3` use it. This function searches
    for the S3 configuration in many places. It applies a precedence between
    the configuration variables, which might be useful: from least to greatest
    (the last listed variables override all the others):

    1. AWS profile
    2. Given arguments
    3. AWS environment variable

    Args:
        endpoint (str): The S3 endpoint (s3.yourdomain.com)
        profile_name (str): The name of the AWS profile.
            Defaults to the default profile in the AWS configuration file.
        requester_pays (bool): True if the endpoint uses "requester pays"
        no_sign_request (bool): True if the endpoint is in open access
        **kwargs: Other arguments passed to :code:`s3_args`

    Returns:
        s3fs.S3FileSystem: The S3 filesystem, registered in the fsspec cache
    """
    kwargs_cp = kwargs.copy()
    kwargs_cp["endpoint"] = endpoint
    kwargs_cp["profile_name"] = profile_name
    kwargs_cp["requester_pays"] = requester_pays
    kwargs_cp["no_sign_request"] = no_sign_request

    args = s3_args(**kwargs_cp)
    fs = s3fs.S3FileSystem(**args["s3fs"])
    return fs


def define_s3_client(
    endpoint=None,
    profile_name=None,
    requester_pays: bool = False,
    no_sign_request: bool = False,
    **kwargs,
):
    """
    Deprecated no-op kept for sertit 1.x compatibility: it only warns, it does nothing.

    Since sertit 2.0 nothing is configured globally anymore: cloud paths carry
    their own storage options (see :func:`s3_storage_options`), or run inside
    :func:`s3_env` / :func:`temp_s3` scopes, which export the resolved
    configuration as :code:`AWS_*` environment variables.

    Args:
        endpoint (str): The S3 endpoint (s3.yourdomain.com), ignored
        profile_name (str): The name of the AWS profile, ignored
        requester_pays (bool): True if the endpoint uses "requester pays", ignored
        no_sign_request (bool): True if the endpoint is in open access, ignored
        **kwargs: Other arguments, ignored

    Returns:
        None
    """
    deprecation_warning(
        "define_s3_client is deprecated and does nothing since sertit 2.0: cloud paths"
        " are not configured globally anymore. Use s3_env or temp_s3 scopes, or attach"
        " s3_storage_options() to the cloud paths."
    )
    return None


def download(src: AnyPathStrType, dst: AnyPathStrType) -> Path:
    """Download a cloud path to a local destination, preserving directory structure.

    Cloud :code:`src` paths must carry their storage options (see
    :func:`s3_storage_options`), as nothing is injected globally.

    Args:
        src (:any:`AnyPathStrType`): Cloud path to download (file or directory)
        dst (:any:`AnyPathStrType`): Local destination (file or folder)

    Returns:
        Path: Local path of the downloaded file or folder
    """
    from sertit import AnyPath

    src = AnyPath(src)
    dst = Path(dst)  # ty: ignore[invalid-argument-type] (dst is local by contract)
    if src.is_dir():
        # Cloud directory: download its contents into dst
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_dir():
                download(f, dst / str(f.relative_to(src)))
            elif f.is_file():
                target = dst / str(f.relative_to(src))  # str: f is an S3Path
                target.parent.mkdir(parents=True, exist_ok=True)
                # Stream block by block: never load the whole object in memory
                f.fs.get_file(str(f), str(target))
            # else: S3 directory marker object, skip
        return dst
    if dst.is_dir():
        dst = dst / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.fs.get_file(str(src), str(dst))
    return dst


@utils.requires(("rasterio", "geo"))
def s3_args(*args, **kwargs) -> dict[str, dict[str, Any]]:
    """
    This function returns ready-to-use configurations for rasterio, pyogrio and s3fs.
    For each in-house input configuration, it applies the function :code:`args_dict`.

    Args:
        *args: Unused
        **kwargs: Arguments used to build the configurations

    Returns:
        dict[str, dict[str, Any]]: Configurations for rasterio, pyogrio and s3fs

    """
    import rasterio

    in_house_configs = in_house_s3_configs()

    s3_client_args_l = in_house_configs["s3fs"]
    args_pyogrio_l = in_house_configs["pyogrio"]
    args_rasterio_l = in_house_configs["rasterio"]

    s3_client_args = args_dict(s3_client_args_l, kwargs)
    args_pyogrio = args_dict(args_pyogrio_l, kwargs)

    args_rasterio = args_dict(args_rasterio_l, kwargs)
    args_rasterio_env = rasterio.env.getenv() if rasterio.env.hasenv() else {}
    args_rasterio_env.update(args_rasterio)

    return {
        "s3fs": s3_client_args,
        "pyogrio": args_pyogrio,
        "rasterio": args_rasterio,
    }


def args_dict(args_l: list[dict[str, Any]], kwargs: dict[str, Any]) -> dict[str, Any]:
    """
    This function converts a single in-house S3 configuration to a dictionary containing ready to use key/value parameters.

    The input is a list of dict to process. Each dictionary can contain the following key:
    - name: The name of the key in the output dict. If not given, the name of the key is the value of the kwargs key.
    - kwargs: The name of the kwargs argument whose value is taken to set the value in the output dict.
    - env: The name of the environment variable whose value is taken to set the value in the output dict.
    - prefix: A prefix added to the value in the output dict.

    For example, if the environment variable "AWS_PROFILE" is unset, the following input:
    args_l = [{"name": "AWS_PROFILE", "kwargs": "profile_name", "env": "AWS_PROFILE"}], kwargs={"profile_name": "unistra"}
    will output:
    {"AWS_PROFILE": "unistra"}

    Here is the order of precedence from least to greatest
    (the last listed configuration variables override all other variables):

    1. Default value from key "default".
    2. Value from kwargs.
    3. Value from environment variable.

    If no value is found, the output dict will not contain the wanted parameter.

    Args:
        args_l (list[dict]): A list of parameters to extract. Each element will give a single key/value parameter.
        kwargs (dict): Considered kwargs input to set the parameters.

    Returns:
        dict: Ready-to-use key/value parameters

    """
    ret = {}
    for arg in args_l:
        arg_name = arg["name"] if "name" in arg else arg["kwargs"]

        # First, set with default value
        arg_value = arg.get("default")
        if arg_value is not None:
            ret[arg_name] = arg_value
        # Override with kwargs
        arg_value = kwargs.get(arg["kwargs"]) if arg.get("kwargs") is not None else None
        if arg_value is not None:
            ret[arg_name] = arg_value
        # Override with environment variable
        env_key = arg.get("env")
        arg_value = os.getenv(env_key) if env_key is not None else None
        if arg_value is not None and arg_value != "":
            ret[arg_name] = arg_value

        if arg.get("prefix") is not None and ret.get(arg_name) is not None:
            ret[arg_name] = arg.get("prefix") + ret[arg_name]

    # Some exceptions
    if ret.get("AWS_NO_SIGN_REQUEST") is not None:
        ret["AWS_NO_SIGN_REQUEST"] = "YES" if ret["AWS_NO_SIGN_REQUEST"] else "NO"
    if ret.get("AWS_REQUEST_PAYER") is not None:
        ret["AWS_REQUEST_PAYER"] = "requester" if ret["AWS_REQUEST_PAYER"] else None

    return ret
