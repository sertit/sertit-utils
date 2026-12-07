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
"""Sertit exception types."""

from typing import Any


class SertitException(Exception):
    """
    A base class for Sertit exceptions.

    Example:
        >>> try:
        ...     raise SertitException("something went wrong")
        ... except SertitException as e:
        ...     print(e)
        something went wrong
    """

    def __init__(self, message: Any = "") -> None:
        super().__init__(message)


class ListCondaEnvError(SertitException):
    """
    Raised when listing conda environments fails.

    Example:
        >>> issubclass(ListCondaEnvError, SertitException)
        True
    """

    def __init__(self, message: Any = "Failed to list conda environments") -> None:
        super().__init__(message)
