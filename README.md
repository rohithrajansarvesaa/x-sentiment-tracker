# X Sentiment Tracker

Run instructions (fix for `ModuleNotFoundError: No module named 'src'`)

If you previously ran `python src/train.py` and got `ModuleNotFoundError: No module named 'src'`, do one of the following from the project root:

- Preferred — run as module (requires `src/__init__.py` present):

```bash
python -m src.train --input data/sentiment140.csv --output models/
```

- Alternative — set `PYTHONPATH` so the parent folder is on `sys.path`:

```bash
PYTHONPATH=. python src/train.py --input data/sentiment140.csv --output models/
```

Both approaches ensure the `src` package is importable and resolve the error.
