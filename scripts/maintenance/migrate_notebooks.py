"""One-off migration of the notebooks to the reorganized repository layout.

Rewrites import statements and file paths in the notebooks so that they use
the installable ``nlstab`` package and the repository-level ``analyses/``,
``figures/`` and ``data/`` folders, instead of ``notebooks/resources`` on
``sys.path``, ``os.getcwd()``-relative folders and hard-coded Windows paths.

Only the source of code and markdown cells is changed: outputs, execution
counts and metadata are left untouched, and the JSON is written back with
the same formatting, so that the git diff contains only the edited lines.

Usage (from the repository root)::

    python scripts/maintenance/migrate_notebooks.py --dry-run   # print diffs
    python scripts/maintenance/migrate_notebooks.py             # apply
"""

import argparse
import difflib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
PATH_NAMES = ("ANALYSES_DIR", "FIGURES_DIR", "DATA_DIR", "STW_DATA_DIR")
WIN_REPO = r"C:\\Users\\qa21944\\Github\\phd-jupyter-notebooks\\notebooks"

# (pattern, replacement) pairs applied to every code cell, in order
CODE_RULES = [
    # --- sys.path manipulations replaced by the installed package ---
    (r"# Add parent directory to path and import thesis settings\n", "# Import thesis settings\n"),
    (r"parent_directory = os\.path\.join\(os\.path\.dirname\(os\.getcwd\(\)\)\)\n"
     r"sys\.path\.append\(parent_directory\)\n", ""),
    (r"(# Add main repository directory to path\n)?"
     r"main_directory = os\.path\.join\(os\.path\.dirname\(os\.path\.dirname\(os\.getcwd\(\)\)\)\)\n"
     r"sys\.path\.append\(main_directory\)\n(\n(?=\S))?", ""),
    (r"# When Jupyter's CWD is the notebook's own directory.*?"
     r"    sys\.path\.insert\(0, _parent\)\n\n", ""),
    # --- imports ---
    (r"^from settings import \*", "from nlstab.thesis_settings import *"),
    (r"\bfrom resources\.STW\.(\w+) import", r"from nlstab.stw.\1 import"),
    (r"\bfrom resources\.STW import", "from nlstab.stw import"),
    (r"\bfrom resources\.NastranBuilder import", "from nlstab.nastran_builder import"),
    (r"\bfrom resources\.(\w+) import", r"from nlstab.\1 import"),
    (r"\bfrom resources import", "from nlstab import"),
    (r"(module|modules) from resources folder", r"\1 from nlstab package"),
    # --- output folders ---
    (r"os\.path\.join\(\s*os\.getcwd\(\),\s*([\"'])analyses\1,[ \t]+\n", "os.path.join(ANALYSES_DIR,\n"),
    (r"os\.path\.join\(\s*os\.getcwd\(\),\s*([\"'])analyses\1,", "os.path.join(ANALYSES_DIR,"),
    (r"os\.path\.join\(\s*os\.getcwd\(\),\s*([\"'])figures\1,", "os.path.join(FIGURES_DIR,"),
    (r"r\"" + WIN_REPO + r"\\analyses\\([^\"]+)\"", r'os.path.join(ANALYSES_DIR, "\1")'),
    (r"PRESENTATION_DIRECTORY_PATH = r\"C:\\Users\\qa21944\\University of Bristol\\[^\"]*\\SciTech2024\"",
     'PRESENTATION_DIRECTORY_PATH = os.path.join(FIGURES_DIR, "SciTech2024_Presentation")\n'
     "os.makedirs(PRESENTATION_DIRECTORY_PATH, exist_ok=True)"),
    # --- input data ---
    (r"os\.path\.join\(os\.getcwd\(\), \"resources\", \"DATA_Taylor_20201201_ALL\"\)",
     'os.path.join(DATA_DIR, "ucrm-9-profiles-taylor2020")'),
    (r"r\"" + WIN_REPO + r"\\resources\\DATA_Taylor_20201201_ALL\"",
     'os.path.join(DATA_DIR, "ucrm-9-profiles-taylor2020")'),
    (r"os\.path\.join\(os\.getcwd\(\), \"resources\", \"STW\", \"rae2822\.dat\"\)",
     'os.path.join(STW_DATA_DIR, "rae2822.dat")'),
    # Nastran include paths, relative to analyses/<analysis_name>/
    (r"os\.pardir, os\.pardir, \"resources\", \"(kllrh_\w+\.dmap)\"",
     r'os.pardir, os.pardir, "src", "nlstab", "dmap", "\1"'),
    (r"os\.pardir, os\.pardir, 'resources', 'PazyTechnion',", "os.pardir, os.pardir, 'data', 'pazy',"),
    (r"\"resources\",(\s*)\"uCRM-9\",", r'"data",\1"ucrm-9",'),
    (r"os\.path\.join\(os\.pardir, os\.pardir, \"resources\"\)",
     'os.path.join(os.pardir, os.pardir, "data", "ucrm-9")'),
    # illustrations displayed from code in side studies (notebooks/phd-log/side-studies)
    (r"os\.path\.join\('resources', ", "os.path.join(os.pardir, 'images', "),
]


def thesis_rules(chapter):
    """Rules for thesis notebooks, which used their own folder for outputs."""
    figures = (f'FIGURES_DIRECTORY_PATH = os.path.join(FIGURES_DIR, "thesis", "{chapter}")\n'
               "os.makedirs(FIGURES_DIRECTORY_PATH, exist_ok=True)")
    analyses = (f'ANALYSIS_DIRECTORY_PATH = os.path.join(ANALYSES_DIR, "thesis", "{chapter}")\n'
                "os.makedirs(ANALYSIS_DIRECTORY_PATH, exist_ok=True)")
    return [
        (r"^FIGURES_DIRECTORY_PATH = os\.getcwd\(\)$", figures),
        (r"^ANALYSIS_DIRECTORY_PATH = os\.getcwd\(\)$", analyses + "\n" + figures),
        (r"savefig\((\s*)os\.path\.join\(ANALYSIS_DIRECTORY_PATH,", r"savefig(\1os.path.join(FIGURES_DIRECTORY_PATH,"),
    ]


MARKDOWN_RULES = [
    (r"\]\(resources/", "](images/"),
    (r"(src=[\"'])resources/", r"\1images/"),
]


def json_format(raw, nb):
    """Return json.dumps kwargs that reproduce ``raw`` exactly."""
    for kwargs in (dict(indent=1, ensure_ascii=False, sort_keys=True), dict(indent=1, ensure_ascii=False),
                   dict(indent=1, sort_keys=True), dict(indent=1), dict(indent=2, ensure_ascii=False, sort_keys=True)):
        out = json.dumps(nb, **kwargs)
        if out + "\n" == raw:
            return kwargs, "\n"
        if out == raw:
            return kwargs, ""
    raise ValueError("cannot reproduce JSON formatting")


def to_source(text, template):
    """Convert text back to the cell-source representation used in the file."""
    if isinstance(template, str):
        return text
    return text.splitlines(keepends=True)


def add_path_import(cells, names):
    """Add ``from nlstab.paths import ...`` to the first cell with imports or uses."""
    statement = "from nlstab.paths import " + ", ".join(names)
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        text = "".join(cell["source"])
        has_import = re.search(r"^(import|from)\s", text, re.M)
        uses = any(re.search(rf"\b{n}\b", text) for n in names)
        if not (has_import or uses):
            continue
        lines = text.split("\n")
        import_lines = [i for i, line in enumerate(lines) if re.match(r"(import|from)\s", line)]
        if import_lines:  # after the last top-level import of the cell (and its continuation)
            i = import_lines[-1]
            while lines[i].rstrip().endswith(("(", ",", "\\")) and i + 1 < len(lines):
                i += 1
            lines.insert(i + 1, statement)
        else:
            lines.insert(0, statement)
        cell["source"] = to_source("\n".join(lines), cell["source"])
        return
    raise RuntimeError("no cell found for the path import")


def migrate(path, dry_run):
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    kwargs, tail = json_format(raw, nb)
    rel = path.relative_to(NOTEBOOKS_DIR)
    code_rules = list(CODE_RULES)
    if rel.parts[0] == "thesis":
        code_rules += thesis_rules(rel.parts[1])
    for cell in nb["cells"]:
        rules = code_rules if cell["cell_type"] == "code" else MARKDOWN_RULES if cell["cell_type"] == "markdown" else []
        text = "".join(cell["source"])
        new = text
        for pattern, repl in rules:
            new = re.sub(pattern, repl, new, flags=re.M | re.S if "*?" in pattern else re.M)
        if new != text:
            cell["source"] = to_source(new, cell["source"])
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    needed = [n for n in PATH_NAMES if re.search(rf"\b{n}\b", code)
              and not re.search(rf"from nlstab\.paths import [^\n]*\b{n}\b", code)]
    if needed:
        add_path_import(nb["cells"], needed)
    out = json.dumps(nb, **kwargs) + tail
    if out == raw:
        return False
    if dry_run:
        old_src = ["".join(c["source"]) for c in json.loads(raw)["cells"]]
        new_src = ["".join(c["source"]) for c in nb["cells"]]
        for i, (a, b) in enumerate(zip(old_src, new_src)):
            if a != b:
                print("".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True),
                                                   f"{rel} [cell {i}]", f"{rel} [cell {i}]", n=1)))
    else:
        path.write_text(out, encoding="utf-8", newline="")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="print diffs without writing")
    args = parser.parse_args()
    changed = [p for p in sorted(NOTEBOOKS_DIR.rglob("*.ipynb")) if migrate(p, args.dry_run)]
    print(f"{len(changed)} notebooks {'would be ' if args.dry_run else ''}changed")


if __name__ == "__main__":
    main()
