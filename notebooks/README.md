# formalML notebooks

Each published formalML topic has a companion notebook in `notebooks/<folder>/`. The topic's `notebookPath` frontmatter names the exact file, and the videos point here.

## Running a notebook

Clone the repository, then work inside the topic's folder. The commands below use [uv](https://docs.astral.sh/uv/); plain `pip` works too.

**A folder with `pyproject.toml` and `uv.lock`** pins its own environment:

```bash
cd notebooks/<folder>
uv sync
uv run jupyter lab
```

**A folder with `requirements.txt`**:

```bash
cd notebooks/<folder>
uv run --with-requirements requirements.txt --with jupyterlab jupyter lab
```

**A folder with neither** needs the packages its first code cell imports. Most need only `numpy`, `scipy`, `matplotlib` and `scikit-learn`; check the imports first.

The notebooks are tested with Python 3.12. Notebooks that save figures write them to their own folder, or to a `figures/` folder inside it.

## What lives here

Each topic folder holds the notebook, any environment files (`pyproject.toml`, `uv.lock`, `requirements.txt`, `.python-version`), and any `precompute_*.py` scripts that generate data for the site's interactive visualizations. Backups, run logs, caches and virtual environments are excluded by `.gitignore`.
