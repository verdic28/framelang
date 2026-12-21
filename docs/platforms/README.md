# Publishing and platform integrations

The repository includes a Python package, CI workflows, a small Hugging Face Docker Space, a benchmark evidence-review notebook, and platform-specific instructions.

| Platform | Included material | What you still do |
|---|---|---|
| GitHub | Workflows, templates, README, issue templates, project docs | Create a new public repository and push the release; the connected GitHub integration in this session did not expose a create-repository operation |
| PyPI | `pyproject.toml` and OIDC publish workflow | Check the package name, configure a Trusted Publisher/environment, test on TestPyPI, then create a reviewed release |
| Hugging Face Spaces | `platforms/huggingface_space/` Docker Space | Create a Space, upload files, configure provider URL/model/secrets and set usage limits/authentication before public use |
| Kaggle | `benchmarks/notebooks/FrameLang_v10_1_Evidence_Review.ipynb` | Upload the notebook and benchmark artifacts; enable GPU only if reconstructing the original model audit, not for this review notebook |
| Google Colab | Instructions for cloning and running CPU tests or reconstructing optional GPU inference | Mount/download the repository, install the package, and separately provide model/runtime resources if running the historical audit |
| Docker | Root `Dockerfile` and `docs/platforms/DOCKER.md` | Build and run locally; mount data explicitly and inject secrets at runtime |

No platform listing implies an external account, release, Space or package has already been created. The guides explain the manual steps and verification checks.
