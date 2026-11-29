"""Run the code cells of a notebook in one IPython shell (cell magics such as %%writefile included), printing
output live.  Used for batch jobs, where `jupyter nbconvert --execute` hides output until the end.

    MPLBACKEND=Agg python run_nb.py DLDAS_BP2004_synthetic.ipynb
"""
import json
import sys

from IPython.core.interactiveshell import InteractiveShell

sh = InteractiveShell.instance()
nb = json.load(open(sys.argv[1], encoding='utf-8'))
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    print(f'\n===== cell {i} =====', flush=True)
    r = sh.run_cell(''.join(c['source']))
    if not r.success:
        print(f'!! cell {i} failed', flush=True)
        sys.exit(1)
print('\n===== all cells finished =====', flush=True)
