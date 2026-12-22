# Publish to GitHub

1. Create a new **public** repository named `framelang` under the account you want to own the project. Do not initialize it with a README, license or `.gitignore`; those already exist here.
2. From the extracted repository root:

   ```bash
   git init -b main
   git add .
   git commit -m "Initial FrameLang release"
   git remote add origin https://github.com/verdic28/framelang.git
   git push -u origin main
   ```

3. On GitHub, confirm repository visibility is Public, set the short description to `A declarative, model-agnostic runtime for verified LLM workflows`, and add topics: `llm`, `ai`, `python`, `dsl`, `verification`, `structured-output`, `model-agnostic`, `orchestration`.
4. Enable Issues and Discussions, add a social-preview image, check the About panel, and verify the CI badge is green.
5. Create a release tag only after a clean CI run. Suggested release tag: `v0.1.5`.

If you already created a repository with a README, do not overwrite remote history blindly. Inspect the branch first, then merge/rebase or push to a fresh empty repository.
