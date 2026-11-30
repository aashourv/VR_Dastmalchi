# Notebook source

`Dastmalchi_NHB_2026_reproduce.ipynb` (repository root) is generated from the cell sources in this
directory: `p1_front.py` … `p7_methods_close.py` each append markdown (`md()`) and code (`code()`)
cells in paper order, and `build.py` assembles them.

    python dev/notebook_src/build.py Dastmalchi_NHB_2026_reproduce.ipynb     # from the repository root

Edit the `p*.py` files (not the .ipynb) when the manuscript changes, rebuild, and run the notebook:
its final ledger asserts that every recomputed value agrees with `values.json`.
