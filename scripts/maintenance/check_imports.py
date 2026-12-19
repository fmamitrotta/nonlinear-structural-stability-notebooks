"""Check that the import statements of the notebooks run in the current environment.

For every notebook, collect the top-level ``import``/``from`` statements of its
code cells (including parenthesized and backslash-continued ones) and execute
them in a fresh namespace. This catches broken module paths after a
reorganization without running any analysis.

Usage (from the repository root, in the environment used for the notebooks)::

    python scripts/maintenance/check_imports.py                 # all notebooks
    python scripts/maintenance/check_imports.py notebooks/thesis  # a subfolder
"""

import json
import re
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def import_statements(notebook_path):
    """Return the top-level import statements of a notebook, in order."""
    cells = json.loads(Path(notebook_path).read_text(encoding="utf-8"))["cells"]
    statements = []
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).split("\n")
        i = 0
        while i < len(lines):
            if re.match(r"(import|from)\s+\w", lines[i]):
                block = [lines[i]]

                def continues():
                    code = [line.split("#")[0] for line in block]
                    unclosed = sum(c.count("(") - c.count(")") for c in code)
                    return unclosed > 0 or code[-1].rstrip().endswith("\\")

                while continues() and i + 1 < len(lines):
                    i += 1
                    block.append(lines[i])
                statements.append("\n".join(block))
            i += 1
    return statements


def main():
    targets = [Path(a).resolve() for a in sys.argv[1:]] or [REPO_ROOT / "notebooks"]
    notebooks = sorted(p for t in targets for p in ([t] if t.suffix == ".ipynb" else t.rglob("*.ipynb")))
    failures = 0
    for notebook in notebooks:
        namespace = {}
        for statement in import_statements(notebook):
            try:
                exec(statement, namespace)
            except Exception as error:  # report and continue with the next notebook
                failures += 1
                print(f"FAIL {notebook.relative_to(REPO_ROOT)}\n     {statement.splitlines()[0]}\n"
                      f"     {type(error).__name__}: {error}")
                break
        else:
            print(f"ok   {notebook.relative_to(REPO_ROOT)}")
    print(f"\n{len(notebooks) - failures}/{len(notebooks)} notebooks imported successfully")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
