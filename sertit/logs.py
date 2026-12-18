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
"""Logging tools"""

import logging
import logging.config
import os
from datetime import datetime
from typing import Any

LOGGING_FORMAT = "%(asctime)s - [%(levelname)s] - %(message)s"
SU_NAME = "sertit"


def init_logger(*args, **kwargs) -> None:
    """
    Init the right logger according to the SERTIT_LOGGER_TYPE environment variable:

    - if SERTIT_LOGGER_TYPE is not set or "TERMINAL_BASIC", it creates a logger which outputs to STDOUT. Convenient for CLI tools
    - if SERTIT_LOGGER_TYPE == "BACKEND_SUBPROCESS", logs are printed as JSON objects to STDOUT.
      Convenient if you want to stream logs to another process via STDOUT.
      For example, a process running in the arcgispro-eo backend environment.
    - if SERTIT_LOGGER_TYPE == "TERMINAL_ADVANCED", same as "TERMINAL_BASIC" but logs are also recorded in a file.
    - if SERTIT_LOGGER_TYPE == "ARCGIS", logs are output to the ArcGis console (and a temporary file).

    Example:
        >>> logger = logging.getLogger("logger_init_test")
        >>> os.environ["SERTIT_LOGGER_TYPE"] = "TERMINAL_BASIC"
        >>> init_logger(logger, logging.INFO)
        >>> len(logger.handlers) >= 1
        True
        >>> del os.environ["SERTIT_LOGGER_TYPE"]
        >>> shutdown_logger(logger)
    """
    logger_type = os.environ.get("SERTIT_LOGGER_TYPE")
    if logger_type is None or logger_type == "TERMINAL_BASIC":
        init_basic_logger(*args, **kwargs)
    elif logger_type == "BACKEND_SUBPROCESS":
        from sertit.arcpy import init_json_logger

        init_json_logger(*args, **kwargs)
    elif logger_type == "TERMINAL_ADVANCED":
        create_logger(*args, **kwargs)
    elif logger_type == "ARCGIS":
        from sertit.arcpy import init_arcgis_logger

        init_arcgis_logger(*args, **kwargs)


def init_basic_logger(
    curr_logger: logging.Logger,
    log_lvl: int = logging.DEBUG,
    log_format: str = LOGGING_FORMAT,
) -> None:
    """
    Initialize a very basic logger to trace the first lines in the stream.

    To be done before everything (like parsing log_file etc...)

    Args:
        curr_logger (logging.Logger): Logger to be initialized
        log_lvl (int): Logging level to be set
        log_format (str): Logger format to be set

    Example:
        >>> logger = logging.getLogger("logger_test")
        >>> init_basic_logger(logger, logging.INFO)
        >>> logger.level
        20
        >>> shutdown_logger(logger)
    """
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "fmt": {
                    "format": log_format,
                }
            },
            "handlers": {
                "stream": {
                    "level": logging.getLevelName(log_lvl),
                    "class": "logging.StreamHandler",
                    "formatter": "fmt",
                },
            },
            "loggers": {
                curr_logger.name: {
                    "handlers": ["stream"],
                    "propagate": False,
                    "level": logging.getLevelName(log_lvl),
                }
            },
        }
    )


# pylint: disable=R0913
# Too many arguments (8/5) (too-many-arguments)
def create_logger(
    logger: logging.Logger,
    file_log_level: int = logging.DEBUG,
    stream_log_level: int = logging.INFO,
    output_folder: str | None = None,
    name: str | None = None,
    other_loggers_names: list[str] | str | None = None,
    other_loggers_file_log_level: int | None = None,
    other_loggers_stream_log_level: int | None = None,
) -> None:
    """
    Create file and stream logger at the wanted level for the given logger.

    - If you have :code:`colorlog` installed, it will produce colored logs.
    - If you do not give an output folder, it won't create any file logger

    It will also manage the log level of the other loggers you specify.

    Args:
        logger (logging.Logger): Logger to create
        file_log_level (int): File log level
        stream_log_level (int): Stream log level
        output_folder (str): Output folder. Won't create File logger if not specified
        name (str): Name of the log file, prefixed with the date and suffixed with _log. Can be None.
        other_loggers_names (list | str): Other existing logger to manage (setting the right format and log level)
        other_loggers_file_log_level (int): File log level for other loggers
        other_loggers_stream_log_level (int): Stream log level for other loggers

    Example:
        >>> logger = logging.getLogger("logger_test")
        >>> shutdown_logger(logger)
        >>> create_logger(logger, logging.DEBUG, logging.INFO)
        >>> len(logger.handlers)
        1
        >>> shutdown_logger(logger)
    """
    if other_loggers_names is None:
        other_loggers_list: list[str] = []
    elif isinstance(other_loggers_names, list):
        other_loggers_list = other_loggers_names
    else:
        other_loggers_list = [other_loggers_names]

    # Manage other log levels
    if other_loggers_file_log_level is None:
        other_loggers_file_log_level = file_log_level
    if other_loggers_stream_log_level is None:
        other_loggers_stream_log_level = stream_log_level

    # Formatters
    basic_fmter: dict[str, Any] = {
        "format": LOGGING_FORMAT,
    }
    try:
        # 'colorlog.ColoredFormatter' imported but unused
        from colorlog import ColoredFormatter  # noqa: F401

        color_fmter: dict[str, Any] = {
            "()": "colorlog.ColoredFormatter",
            "format": "%(asctime)s - [%(log_color)s%(levelname)s%(reset)s] - %(message_log_color)s%(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
            "reset": True,
            "log_colors": {
                "DEBUG": "white",
                "INFO": "green",
                "WARNING": "cyan",
                "ERROR": "red",
                "CRITICAL": "fg_bold_red,bg_white",
            },
            "secondary_log_colors": {
                "message": {
                    "DEBUG": "white",
                    "INFO": "green",
                    "WARNING": "cyan",
                    "ERROR": "red",
                    "CRITICAL": "bold_red",
                }
            },
            "style": "%",
        }
    except ModuleNotFoundError:
        logger.debug("Impossible to import colorlog, will log without colors.")
        color_fmter = basic_fmter

    # Initiate the logging configuration dictionary
    logging_dict: dict[str, Any] = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"color_fmter": color_fmter, "basic_fmter": basic_fmter},
        "handlers": {
            "stream_main": {
                "level": logging.getLevelName(stream_log_level),
                "class": "logging.StreamHandler",
                "formatter": "color_fmter",
            },
            "stream_other": {
                "level": logging.getLevelName(other_loggers_stream_log_level),
                "class": "logging.StreamHandler",
                "formatter": "color_fmter",
            },
        },
    }

    # Get logger file path
    if output_folder:
        date = datetime.today().replace(microsecond=0).strftime("%y%m%d_%H%M%S")
        log_file_name = f"{date}{f'_{name}' if name else ''}_log.txt"
        log_path = os.path.join(output_folder, log_file_name)

        logging_dict["handlers"].update(
            {
                "file_main": {
                    "level": logging.getLevelName(file_log_level),
                    "class": "logging.FileHandler",
                    "filename": log_path,
                    "formatter": "basic_fmter",
                },
                "file_other": {
                    "level": logging.getLevelName(other_loggers_file_log_level),
                    "class": "logging.FileHandler",
                    "filename": log_path,
                    "formatter": "basic_fmter",
                },
            }
        )
        handlers_main = ["stream_main", "file_main"]
        handlers_other = ["stream_other", "file_other"]
    else:
        handlers_main = ["stream_main"]
        handlers_other = ["stream_other"]

    # Add logger to the config dict
    logging_dict.update(
        {
            "loggers": {
                logger.name: {
                    "handlers": handlers_main,
                    "propagate": False,
                    "level": "DEBUG",
                }
            }
        }
    )

    # Manage other loggers
    if other_loggers_list:
        for log_name in other_loggers_list:
            logging_dict["loggers"].update(
                {
                    log_name: {
                        "handlers": handlers_other,
                        "propagate": False,
                        "level": "DEBUG",
                    }
                }
            )

    logging.config.dictConfig(logging_dict)


def shutdown_logger(logger: logging.Logger) -> None:
    """
    Shutdown logger (if you need to delete the log file for example)

    Args:
        logger (logging.Logger): Logger to shutdown

    Example:
        >>> logger = logging.getLogger("logger_test")
        >>> shutdown_logger(logger)
        >>> # "logger_test" won't log anything until it is re-initialized
    """
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.flush()
        handler.close()


def reset_logging() -> None:
    """
    Reset the root logger (and every other known logger)

    Warning:
        MAYBE OVERKILL

    Example:
        >>> reset_logging()

    """
    manager = logging.root.manager
    manager.disable = logging.NOTSET
    for logger in manager.loggerDict.values():
        if isinstance(logger, logging.Logger):
            logger.setLevel(logging.NOTSET)
            logger.propagate = True
            logger.disabled = False
            logger.filters.clear()
            handlers = logger.handlers.copy()
            for handler in handlers:
                # Copied from `logging.shutdown`.
                try:
                    handler.acquire()
                    handler.flush()
                    handler.close()
                except (OSError, ValueError):  # pragma: no cover
                    pass
                finally:
                    handler.release()
                logger.removeHandler(handler)


def deprecation_warning(msg: str, stacklevel: int = 3) -> None:
    """
    Create a deprecation warning.

    Args:
        msg (str): Deprecation warning
        stacklevel (int): Warning stack level (default: 3, to skip this function and
            its caller)

    Example:
        >>> import warnings
        >>> with warnings.catch_warnings(record=True) as w:
        ...     warnings.simplefilter("always")
        ...     deprecation_warning("This function is deprecated.")
        >>> (len(w), str(w[0].message))
        (1, 'This function is deprecated.')

    """
    from warnings import warn

    warn(
        msg, category=DeprecationWarning, stacklevel=stacklevel
    )  # Don't show this function
