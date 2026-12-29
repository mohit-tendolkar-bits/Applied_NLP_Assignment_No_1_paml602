import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
path = ROOT / "Applied_NLP_Assignment_1.ipynb"
notebook = nbf.read(path, as_version=4)

notebook.cells = [
    cell for cell in notebook.cells
    if "conda run -n base" not in cell.source
]

static_cell = nbf.v4.new_code_cell(
    "import json\n"
    "static = json.load(open('results/static_neighbours.json', encoding='utf-8'))\n"
    "static"
)

insert_at = next(
    i for i, cell in enumerate(notebook.cells)
    if "# Final recommendation" in cell.source
)
notebook.cells.insert(insert_at, static_cell)
nbf.write(notebook, path)
