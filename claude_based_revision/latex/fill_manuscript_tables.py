"""Fill the TBD placeholders of revised_manuscript.tex (wrapper of `python -m ppgrev fill`).

Usage (from the repository root):
    python revision/latex/fill_manuscript_tables.py --tex path/to/revised_manuscript.tex \
        --analysis revision_results/analysis --out path/to/revised_manuscript_filled.tex --copy-figures
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ppgrev.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["fill"] + sys.argv[1:]))
