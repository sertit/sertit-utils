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
Check that docstrings are in sync with the code (run: ``python scripts/docstr_check.py``).

Enforces the convention of ARCHITECTURE.md (Docstrings & typing) on the
public API: every top-level function without a leading underscore must have
a Google-style docstring whose ``Args:`` and ``Returns:`` sections match the
signature:

- every parameter is documented in ``Args:`` (``*args`` / ``**kwargs`` excluded)
- a non-``None`` return annotation requires a ``Returns:`` section
  (context managers annotated ``Generator[...]`` are described in the body)

Deprecated re-export wrappers (docstring pointing to the new location with
``Moved to :func:...``) are exempt, as the canonical function is documented.
"""

import ast
import re
import sys
from pathlib import Path

# Parameter line inside the Args section: "name (type): description"
PARAM_RE = re.compile(r"^(\*{0,2}\w+)\s*(\([^()\n]*\))?\s*:\s+\S")
ARGS_SECTIONS = ("Args:", "Arguments:", "Parameters:")


def parse_doc(doc: str | None) -> tuple[set, bool]:
    """Return (documented parameter names, has Returns section)."""
    if doc is None:
        return set(), False
    lines = doc.splitlines()
    names: set = set()
    has_returns = False
    in_args = False
    sec_indent = 0
    param_indent = None
    for line in lines:
        stripped = line.strip()
        if not in_args:
            if stripped == "Returns:":
                has_returns = True
            elif stripped in ARGS_SECTIONS:
                in_args = True
                sec_indent = len(line) - len(line.lstrip())
            continue
        if not stripped:
            continue
        ind = len(line) - len(line.lstrip())
        if ind <= sec_indent:
            if stripped == "Returns:":
                has_returns = True
            break
        if param_indent is None:
            match = PARAM_RE.match(stripped)
            if match:
                param_indent = ind
                names.add(match.group(1).lstrip("*"))
        elif ind == param_indent:
            match = PARAM_RE.match(stripped)
            if match:
                names.add(match.group(1).lstrip("*"))
    return names, has_returns


def main(root: Path) -> int:
    problems = 0
    for py in sorted(root.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in tree.body:  # top-level definitions only
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_"):
                continue  # private helpers are not rendered in the API docs
            doc = ast.get_docstring(node)
            if doc and "Moved to" in doc:
                continue  # deprecated re-export wrapper
            if doc is None:
                problems += 1
                print(f"{py}:{node.lineno} {node.name}: no docstring")
                continue
            args = node.args
            params = {x.arg for x in args.args + args.kwonlyargs} - {"self", "cls"}
            if args.vararg:
                params.discard(args.vararg.arg)
            if args.kwarg:
                params.discard(args.kwarg.arg)
            doc_params, has_returns = parse_doc(doc)
            missing = params - doc_params
            if missing:
                problems += 1
                print(
                    f"{py}:{node.lineno} {node.name}: missing in Args: {sorted(missing)}"
                )
            if (
                node.returns is not None
                and ast.unparse(node.returns) != "None"
                and not ast.unparse(node.returns).startswith("Generator[")
                and not has_returns
            ):
                problems += 1
                print(
                    f"{py}:{node.lineno} {node.name}: return annotation "
                    "but no 'Returns:' section"
                )
    if problems:
        print(f"\n{problems} docstring problem(s) found")
        return 1
    print("Docstrings are in sync with the code")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(__file__).parent.parent / "sertit"))
