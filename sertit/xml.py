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
"""Tools concerning XML management, simplifying lxml.etree"""

import contextlib
import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any

from lxml.etree import (
    ElementTree,
    XMLSyntaxError,
    _Element,
    fromstring,
    parse,
    tostring,
)
from lxml.html.builder import E

from sertit import AnyPath, archives, path
from sertit.logs import SU_NAME
from sertit.misc import ListEnum
from sertit.types import AnyPathStrType

UTF_8 = "UTF-8"

LOGGER = logging.getLogger(SU_NAME)


def read(xml_path: AnyPathStrType) -> _Element:
    """
    Read an XML file, even stored on the cloud.

    Args:
        xml_path (:any:`AnyPathStrType`): Path to the XML file

    Returns:
        _Element: XML Root

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     xml_path = AnyPath(tmpdir) / "test.xml"
        ...     _ = xml_path.write_text("<root><A>1</A></root>")
        ...     print(read(xml_path).find("A").text)
        1
    """
    xml_path = AnyPath(xml_path)
    try:
        if path.is_cloud_path(xml_path):
            try:
                # Try using read_text (faster)
                root = fromstring(xml_path.read_text())
            except ValueError:
                # Try using read_bytes
                # Slower but works with:
                # {ValueError}Unicode strings with encoding declaration are not supported.
                # Please use bytes input or XML fragments without declaration.
                root = fromstring(xml_path.read_bytes())
        else:
            # pylint: disable=I1101:
            # Module 'lxml.etree' has no 'parse' member, but source is unavailable.
            xml_tree = parse(str(xml_path))
            root = xml_tree.getroot()

    except XMLSyntaxError as exc:  # pragma: no cover
        raise ValueError(f"Invalid metadata XML for {xml_path}!") from exc

    return root


def read_archive(
    path: AnyPathStrType, regex: str | None = None, file_list: list[str] | None = None
) -> _Element:
    """
    Read an XML file from inside an archive (zip or tar).
    Convenient duplicate of :code:`archives.read_archived_xml`.

    Manages two cases:

    - complete path to an XML file stored inside an archive. In this case the file tree from inside the archive should be separated with a :code:`!`. No need to start with zip or tar.
    - path to the archive plus a regex looking inside the archive. Same behaviour as :code:`files.read_archived_xml`.

    Args:
        path (:any:`AnyPathStrType`): Path to the XML file, stored inside an archive or path to the archive itself
        regex (str): Optional. If specified, :code:`path` should be the archive path and :code:`regex` should be used to find the XML file inside the archive.
        file_list (list): List of files contained in the archive. Optional, if not given it will be re-computed.

    Returns:
        _Element: XML Root

    Example:
        >>> import tempfile
        >>> import zipfile
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     archive = AnyPath(tmpdir) / "test.zip"
        ...     with zipfile.ZipFile(archive, "w") as z:
        ...         _ = z.writestr("test.xml", "<root><A>1</A></root>")
        ...     print(read_archive(archive, regex=".*test.xml").find("A").text)
        1
    """

    try:
        if not regex:
            archive, basename = str(path).split("!")
            regex = basename
            if archive.startswith("zip://") or archive.startswith("tar://"):
                archive = archive[5:]
            # Keep the original path's storage options for cloud archives
            path = AnyPath(archive, **getattr(path, "storage_options", {}))

        return archives.read_archived_xml(path, regex, file_list=file_list)

    except XMLSyntaxError as exc:  # pragma: no cover
        raise ValueError(f"Invalid metadata XML for {path}!") from exc


def write(xml: _Element, path: str) -> None:
    """
    Write an Element to disk

    Args:
        xml (_Element): XML root
        path (str): Path where to write the XML file

    Example:
        >>> root = fromstring("<root><A>1</A></root>")
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     out = AnyPath(tmpdir) / "out.xml"
        ...     write(root, out)
        ...     print(out.read_text().splitlines()[-1])
        </root>
    """
    ElementTree(xml).write(str(path), pretty_print=True)


def add(el: _Element, field: str, value: Any) -> None:
    """
    Add in place a field to a given element

    Args:
        el (_Element): Element to complete
        field (str): New field
        value: Value to set

    Example:
        >>> root = fromstring("<root><A>1</A></root>")
        >>> add(root, "B", 2)
        >>> root.find("B").text
        '2'
    """
    el.append(E(field, str(value)))


def remove(xml: _Element, field: str) -> None:
    """
    Remove in place field from a :code:`lxml _Element`

    Args:
        xml (_Element): Root XML
        field (str): Field to remove

    Example:
        >>> root = fromstring("<root><A>1</A><B>2</B></root>")
        >>> remove(root, "B")
        >>> [el.tag for el in root]
        ['A']
    """
    [el.getparent().remove(el) for el in xml.iterfind(f".//{field}")]


def update_attrib(xml: _Element, field: str, attribute: str, value: Any) -> None:
    """
    Update in place an attribute of a field with a given value

    Args:
        xml (_Element): Root XML
        field (str): Field to update
        attribute (str): Attribute to update
        value (Any): Value to set

    Example:
        >>> root = fromstring('<root><A attr="1"/></root>')
        >>> update_attrib(root, "A", "attr", 2)
        >>> root.find("A").get("attr")
        '2'
    """
    [el.attrib.update({attribute: str(value)}) for el in xml.iterfind(f".//{field}")]


def update_txt(xml: _Element, field: str, value: Any) -> None:
    """
    Update in place the text of a field

    Args:
        xml (_Element): Root XML
        field (str): Field to update
        value (Any): Value to set

    Example:
        >>> root = fromstring("<root><A>1</A></root>")
        >>> update_txt(root, "A", 2)
        >>> root.find("A").text
        '2'
    """
    try:
        xml.find(f".//{field}").text = str(value)
    except AttributeError:
        LOGGER.warning(f"Not existing {field} in XML!")
        pass


def update_txt_fct(xml: _Element, field: str, fct: Callable[..., Any]) -> None:
    """
    Update in place the text of a field by applying a function to the value of the given field

    Args:
        xml (_Element): Root XML
        field (str): Field to update
        fct (Callable): Function to apply

    Example:
        >>> root = fromstring("<root><A>hello</A></root>")
        >>> update_txt_fct(root, "A", str.upper)
        >>> root.find("A").text
        'HELLO'
    """
    try:
        elem = xml.find(f".//{field}")
        value = elem.text
        elem.text = str(fct(value))
    except AttributeError:
        LOGGER.warning(f"Not existing {field} in XML!")
        pass


def convert_to_xml(src_ds: Any, attributes: list[str]) -> _Element:
    """
    Convert a dataset containing the given attributes (e.g. a netCDF dataset)
    to a :code:`lxml _Element`.

    Args:
        src_ds (Any): Any dataset containing the given attribute list
        attributes (list): List of attributes to set in the wanted XML

    Returns:
        _Element: Wanted XML

    Example:
        >>> class MyDS:
        ...     name = "my_ds"
        ...     date = datetime(2020, 5, 5)
        >>> xml_root = convert_to_xml(MyDS(), ["name", "date"])
        >>> [(el.tag, el.text) for el in xml_root]
        [('name', 'my_ds'), ('date', '2020-05-05T00:00:00')]
    """
    # Create XML attributes
    global_attr = []
    for attr in attributes:
        if hasattr(src_ds, attr):
            # Get it formatted
            val = getattr(src_ds, attr)
            if isinstance(val, ListEnum):
                str_val = val.value
            elif isinstance(val, datetime):
                str_val = val.isoformat()
            else:
                with contextlib.suppress(AttributeError):
                    # gpd, pd...
                    val = val.iat[0]
                str_val = str(val)
            global_attr.append(E(attr, str_val))

    xml = E.data(*global_attr)
    xml_el = fromstring(
        tostring(xml, pretty_print=True, xml_declaration=True, encoding=UTF_8)
    )

    return xml_el


def dict_to_xml(
    dict_to_cv: dict[str, Any], attributes: list[str] | None = None
) -> _Element:
    """
    Convert a dict containing the given attributes to a :code:`lxml _Element`.

    Replacements in keys:

    - :code:`" "` to :code:`"_"`
    - :code:`"("` to :code:`"_"`
    - :code:`")"` to :code:`""`

    Args:
        dict_to_cv (dict): Dict to convert into an XML
        attributes (list): List of attributes to set in the wanted XML

    Returns:
        _Element: Wanted XML

    Example:
        >>> xml_root = dict_to_xml({"A": "T", "date": datetime(2020, 5, 5)})
        >>> [(el.tag, el.text) for el in xml_root]
        [('A', 'T'), ('date', '2020-05-05T00:00:00')]
    """
    # Create XML attributes
    global_attr = []

    if attributes is None:
        attributes = list(dict_to_cv.keys())

    for attr in attributes:
        val = dict_to_cv.get(attr)
        if val is not None:
            # Get it formatted
            if isinstance(val, ListEnum):
                str_val = val.value
            elif isinstance(val, datetime):
                str_val = val.isoformat()
            else:
                with contextlib.suppress(AttributeError):
                    # gpd, pd...
                    val = val.iat[0]
                str_val = str(val)
            global_attr.append(
                E(attr.replace(" ", "_").replace("(", "_").replace(")", ""), str_val)
            )

    xml = E.data(*global_attr)
    xml_el = fromstring(
        tostring(xml, pretty_print=True, xml_declaration=True, encoding=UTF_8)
    )

    return xml_el


def df_to_xml(src_ds: Any) -> _Element:
    """
    Convert a :code:`pandas.DataFrame` or similar (which has a :code:`.to_xml()` method)
    to a :code:`lxml _Element`.

    Args:
        src_ds (Any): DataFrame-like object to convert

    Returns:
        _Element: Converted XML

    Example:
        >>> class FakeDF:
        ...     def to_xml(self, index=False):
        ...         return "<A>1</A>"
        >>> df_to_xml(FakeDF()).tag
        'A'
    """
    return fromstring(bytes(src_ds.to_xml(index=False), UTF_8))


def to_string(xml: _Element) -> str:
    """
    Convert XML root to string

    Args:
        xml (_Element): Root XML

    Returns:
        str: XML as a string

    Example:
        >>> s = to_string(fromstring("<root><A>1</A></root>"))
        >>> s.startswith("<?xml version='1.0'")
        True
    """
    return tostring(
        xml, pretty_print=True, xml_declaration=True, encoding=UTF_8
    ).decode(UTF_8)
