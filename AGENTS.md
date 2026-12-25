# nfl-feature-store

Builds NFL feature tables as parquet files for downstream models.

## Where things live

- `feature_store_runner.py`: entry point; lists the stores it writes.
- `src/pipelines/`: one builder per store. Loading and feature work come from the `nfl-data-loader` package, pinned by commit in `requirements.txt`.
- `src/checks.py`: checks a season before it is saved.
- `data/feature_store/`: outputs, one parquet per season.
- `data/data_dictionaries/`: column meanings.
- `tests/`: offline tests of the runner.

## Run and test

Python 3.10.5 in the workflow. Run from the repo root.

```
pip install -r requirements.txt
python feature_store_runner.py
python -m unittest tests.test_runner
```

## Data rules

- Parquet files are generated; never hand edit them.
- The runner writes only the current season of `event/regular_season_game` and `player/fantasy`. Earlier seasons are not rebuilt, and last season's file must exist.
- `player/off/regular_season_game` and `data/pump/` are not written by the runner.
- The daily workflow commits new data to `main`.

## Conventions

- Check every store before writing any. A failed check leaves all files unchanged.
- Write to a temporary folder, then call `os.replace` per file. A later failure leaves earlier replacements in place.
- A new or removed column fails the check against last season's file.
- Tests use `unittest` with made-up data and no network.

## Domain docs

Domain docs: single-context. Read GLOSSARY.md before naming things and use its words; read docs/adr/ if present.
