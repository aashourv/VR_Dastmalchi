import nbformat, sys, glob, os
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
CELLS = []
def md(s): CELLS.append(new_markdown_cell(s.strip('\n')))
def code(s): CELLS.append(new_code_cell(s.strip('\n')))
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p*.py'))):
    exec(open(f).read())
nb = new_notebook(cells=CELLS, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                          'language_info': {'name': 'python'}, 'colab': {'provenance': []}})
out = sys.argv[1]
nbformat.write(nb, out)
print(len(CELLS), 'cells ->', out, '| code cells:', sum(c.cell_type == 'code' for c in CELLS))
