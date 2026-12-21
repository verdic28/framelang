# Publish FrameLang to PyPI through GitHub Actions

This repository builds the distribution **`framelang-ai`** (Python import: `framelang`). The current source version is `0.1.1`.

## 1. Check the package name

PyPI names are global. Before publishing, sign in to PyPI and check whether `framelang-ai` is available. If it is already owned by someone else, do not try to claim it; choose a different distribution name and update `pyproject.toml`, the README and the workflow URL before publishing.

## 2. Register the PyPI Trusted Publisher (one-time account action)

For a new project, PyPI supports registering a pending Trusted Publisher before the first upload. Sign in at:

https://pypi.org/manage/account/publishing/

Add a GitHub Actions publisher with these exact values:

| PyPI field | Value |
|---|---|
| Project name | `framelang-ai` |
| Owner | `verdic28` |
| Repository | `framelang` |
| Workflow filename | `publish.yml` |
| Environment name | `pypi` |

The workflow uses GitHub OIDC: no PyPI API token, username or password is stored in GitHub. For additional protection, configure the GitHub environment named `pypi` with required reviewer approval and restrict deployments to the default branch.

Official instructions:
- https://docs.pypi.org/trusted-publishers/adding-a-publisher/
- https://docs.pypi.org/trusted-publishers/using-a-publisher/

## 3. Verify the source before releasing

From a clean clone:

```bash
python -m pip install -e ".[dev,mcp]"
pytest -q
framelang validate examples/quickstart.fl
python examples/quickstart.py
python -m build
python -m twine check dist/*
```

GitHub Actions repeats the test and build checks for the release before publishing.

## 4. Publish version 0.1.1

After the publisher is registered and the GitHub environment is protected:

1. Open https://github.com/verdic28/framelang/releases/new
2. Choose or create tag `v0.1.1` targeting the commit containing `pyproject.toml` version `0.1.1`.
3. Set release title to `FrameLang 0.1.1`.
4. Add release notes from `CHANGELOG.md`.
5. Publish the GitHub release.
6. Open the Actions tab and inspect the `Publish to PyPI` workflow. Approve the `pypi` environment deployment when GitHub requests approval.

The `.github/workflows/publish.yml` workflow builds distributions, checks them with Twine, runs tests, then uploads using `pypa/gh-action-pypi-publish` with OIDC.

## 5. Verify the published release

When the workflow succeeds:

```bash
python -m pip install --upgrade framelang-ai
python -c "import framelang; print(framelang.__version__)"
```

Expected version: `0.1.1`.

Project page: https://pypi.org/project/framelang-ai/

## Security notes

- Never commit a PyPI API token.
- Do not add credentials to the workflow YAML.
- Keep the publishing environment separate from ordinary CI.
- Require approval for production PyPI uploads.
- Review release contents before publishing. A published version cannot simply be overwritten; use a new version for corrections.
- The release workflow only publishes a GitHub release event. It does not publish on every push to `main`.
