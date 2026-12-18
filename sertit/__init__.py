# -*- coding: utf-8 -*-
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
**Source Code**: https://github.com/sertit/sertit-utils
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from upath import UPath

try:
    import cloudpathlib  # sertit 1.x compatibility only, not a dependency
except ImportError:
    cloudpathlib = None


def AnyPath(*args: Any, **kwargs: Any) -> UPath:
    """
    Build a local or cloud path, converting sertit 1.x cloudpathlib paths.

    cloudpathlib path objects are deprecated: they are converted to
    :code:`UPath` with a deprecation warning, and this compatibility layer
    will be removed in a future release. When cloudpathlib is installed,
    invalid inputs raise its :code:`AnyPathTypeError` (a :code:`TypeError`
    subclass, as in sertit 1.x), otherwise the :code:`TypeError` of
    :code:`UPath`.

    Bare :code:`s3://` paths built while :code:`AWS_S3_ENDPOINT` is set without
    :code:`AWS_ENDPOINT_URL` warn: botocore does not read the legacy name.

    By design, AnyPath will need to refresh botocore's session to apply an environment change if :code:`storage_options` is not given.
    Pass :code:`refresh_session=True` to enforce this behaviour.

    Args:
        *args: Path components, as str, :code:`pathlib.Path` or :code:`UPath`
        **kwargs: Storage options forwarded to :code:`UPath`, e.g. from
            :func:`sertit.s3.s3_storage_options`

    Returns:
        UPath: The local or cloud path

    Example:
        >>> p = AnyPath("/tmp") / "file.txt"  # doctest: +SKIP
    """
    import os
    import warnings
    from upath import UPath

    if (
        args
        and str(args[0]).startswith("s3://")
        and "endpoint_url" not in kwargs
        and os.environ.get("AWS_S3_ENDPOINT")
        and not os.environ.get("AWS_ENDPOINT_URL")
    ):
        # botocore's chain (bare s3 paths) knows AWS_ENDPOINT_URL, not the legacy name
        warnings.warn(
            "AWS_S3_ENDPOINT is not read by bare cloud paths: set AWS_ENDPOINT_URL "
            "to the same value or attach s3_storage_options() to the path.",
            UserWarning,
            stacklevel=2,
        )

    # Handle session refreshing without having the user to manually import aiobotocore
    refresh = kwargs.pop("refresh_session", None)
    if refresh:
        from aiobotocore.session import AioSession

        kwargs["session"] = AioSession()

    if (
        cloudpathlib is not None
        and args
        and isinstance(args[0], cloudpathlib.CloudPath)
    ):
        from sertit.logs import deprecation_warning

        deprecation_warning(
            "Passing cloudpathlib paths is deprecated since sertit 2.0 and will not be"
            f" supported anymore: {args[0]} converted to UPath. Storage options are not"
            " carried over: attach s3_storage_options() to the result or run inside"
            " s3_env/temp_s3 scopes. Use str, pathlib or UPath objects instead."
        )
        return UPath(str(args[0]), *args[1:], **kwargs)
    try:
        return UPath(*args, **kwargs)
    except TypeError as e:
        if cloudpathlib is None:
            raise
        from cloudpathlib.exceptions import AnyPathTypeError

        raise AnyPathTypeError(str(e)) from e


# flake8: noqa
from .__meta__ import (
    __version__,
)
