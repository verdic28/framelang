# Publish the Python package to PyPI

The distribution name in `pyproject.toml` is `framelang-ai`; the Python import package is `framelang`. Check that the name is available on PyPI before publishing. A package name is a global namespace: if it is taken, choose a new distribution name and update this file and `pyproject.toml` before the first release.

## Build and inspect locally

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m build
python -m twine check dist/*
```

Upload to TestPyPI first:

```bash
python -m twine upload --repository testpypi dist/*
python -m pip install --index-url https://test.pypi.org/simple/ framelang-ai
```

Then configure a PyPI Trusted Publisher for the GitHub repository owner/name and `.github/workflows/publish.yml`. Use the GitHub environment name `pypi` and require a manual approval gate for the production publishing environment. The included workflow uses GitHub OIDC rather than a long-lived API token.

Publish by creating a GitHub release after CI passes. Review the artifacts and release notes before approving the `pypi` environment. Do not use `python setup.py upload` or commit a PyPI token.
