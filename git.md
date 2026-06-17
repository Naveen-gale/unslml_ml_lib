# UNSLML Developer Guide & PyPI Publishing Documentation

This document contains instructions for local setup, repository structure, testing, and step-by-step instructions on packaging and publishing `unslml` to PyPI.

---

## 📁 Repository Folder Structure

```text
unslml_ml_lib/
│
├── unslml/                   # Core Package source files
│   ├── __init__.py           # Package setup and exports
│   ├── automl.py             # Main AutoML pipeline logic
│   ├── data/
│   │   └── loader.py         # CSV loading utility
│   ├── preprocessing/
│   │   └── preprocess.py     # Stateful encoders and numeric parsers
│   ├── models/
│   │   └── classifier.py     # Classifiers and regressors with GridSearchCV
│   └── utils/
│       └── metrics.py        # Custom metric definitions
│
├── test.py                   # Run and verification script
├── setup.py                  # PyPI package distribution config
├── pyproject.toml            # Modern build-system and dependencies configuration
├── git.md                    # Developer and PyPI publishing guide (this file)
├── README.md                 # User-facing pip documentation
└── requirements.txt          # Library dependencies
```

---

## 🚀 Local Setup & Development

To set up a local development environment for modifying, testing, or building the `unslml` package:

### 1. Set Up editable installation
Editable mode allows your changes to the library source files (`unslml/`) to take effect immediately in your python environment without having to reinstall:

```bash
# 1. cd into the project root directory
cd unslml_ml_lib

# 2. Install requirements and package in editable mode
pip install -r requirements.txt
pip install -e .
```

### 2. Verify with test script
Run the test script to train the model, verify saving features, load the generated `.pkl` file, and predict on sample rows:

```bash
python test.py
```

---

## 📦 Publishing the Package to PyPI (pip)

This section guides you through packaging and uploading `unslml` to the PyPI registry.

### Prerequisite
1. Create an account at [PyPI](https://pypi.org/account/register/).
2. Generate an API token from your Account Settings and save it.

### Step 1: Install Packaging Tools
Install the standard python builder and twine tools:

```bash
pip install --upgrade build twine
```

### Step 2: Build Distributions
Compile the package distribution files (creating source archive and built distribution wheels):

```bash
python -m build
```

This compiles your source and places the generated packages in a new `dist/` directory:
* `dist/unslml-0.1.0-py3-none-any.whl` (Wheel Distribution)
* `dist/unslml-0.1.0.tar.gz` (Source Archive)

### Step 3: Test Upload (Optional)
Upload to the TestPyPI environment first to verify the metadata looks correct:

```bash
python -m twine upload --repository testpypi dist/*
```

### Step 4: Publish to Live PyPI
Upload your compiled wheels directly to the official PyPI server:

```bash
python -m twine upload dist/*
```

* **Username**: `__token__`
* **Password**: `pypi-your-generated-api-token`

Once uploaded, anyone in the world will be able to download and use your library:
```bash
pip install unslml
```
