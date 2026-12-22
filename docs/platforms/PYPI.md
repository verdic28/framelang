# Publish FrameLang 0.1.5 to PyPI through GitHub Actions

The distribution name is `framelang-ai` and the Python import package is `framelang`. The release workflow uses PyPI Trusted Publishing (OIDC), not a long-lived API token.

## One-time PyPI setup

1. Check whether `framelang-ai` is available and whether a pending publisher can be registered for it.
2. Open https://pypi.org/manage/account/publishing/ while signed in.
3. Register a GitHub Actions publisher with these values:

| Field | Value |
|---|---|
| Project name | `framelang-ai` |
| Owner | `verdic28` |
| Repository | `framelang` |
| Workflow filename | `publish.yml` |
| Environment name | `pypi` |

4. In GitHub repository settings, create the `pypi` environment. Require approval for production publishing and restrict it to the default branch.

Official guidance: [Adding a publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) and [Using a publisher](https://docs.pypi.org/trusted-publishers/using-a-publisher/).

## Validate locally

```bash
python -m pip install -e ".[dev,mcp,gemini]"
pytest -q
framelang validate examples/quickstart.fl
python examples/quickstart.py
python -m build
python -m twine check dist/*
```

The Gemini integration tests use a fake client. They do not call the live Gemini API and do not require `GEMINI_API_KEY`.

## Publish 0.1.5

1. Verify `pyproject.toml` declares version `0.1.5`.
2. Open https://github.com/verdic28/framelang/releases/new.
3. Create tag `v0.1.5` targeting the commit with that package version.
4. Set release title to `FrameLang 0.1.5` and use the release notes in `CHANGELOG.md`.
5. Publish the release.
6. Inspect the `Publish to PyPI` workflow. The test job, version/tag check and build/Twine job must all pass before the publishing job starts.
7. Approve the `pypi` environment deployment if GitHub requires approval.

The workflow builds the wheel and source distribution, runs the full tests (including MCP and Gemini adapter tests), validates the distribution metadata with Twine, then publishes the exact artifacts using `pypa/gh-action-pypi-publish` and OIDC.

## Verify the release

After the workflow succeeds:

```bash
python -m pip install --upgrade framelang-ai
python -c "import framelang; print(framelang.__version__)"
```

Expected version: `0.1.5`.

Project page: https://pypi.org/project/framelang-ai/

## Security

- Never commit a PyPI API token or add credentials to the workflow.
- Use the `pypi` GitHub environment as the only production publishing trust boundary.
- Require environment approval where possible.
- Review the tag and release artifacts before publishing. PyPI releases should be treated as immutable; use a new package version for corrections.
- Publishing is triggered by a GitHub `release.published` event, not by every push to `main`.
