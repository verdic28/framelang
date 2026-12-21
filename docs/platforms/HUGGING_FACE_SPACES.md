# Publish a FrameLang demo on Hugging Face Spaces

The repository includes a Docker Space demo under `platforms/huggingface_space/`. It calls an OpenAI-compatible inference endpoint; it does not bundle or download a large LLM.

1. Create a new Space and choose **Docker**. Decide whether the demo should be public or private. Hugging Face documents Gradio, Docker and static Spaces; Docker is appropriate here because the Space installs this package and runs a custom app. See the [Spaces overview](https://huggingface.co/docs/hub/spaces-overview) and [Docker Spaces guide](https://huggingface.co/docs/hub/spaces-sdks-docker).
2. Upload the full FrameLang repository contents to the Space repository. Copy `platforms/huggingface_space/README.md` to the Space repository root as `README.md`, copy the included `Dockerfile` to the root, and copy `platforms/huggingface_space/app.py` to root as `app.py`.
3. In Space Settings → Variables and secrets, add `FRAMELANG_BASE_URL`, `FRAMELANG_MODEL`, and (as a Secret) `FRAMELANG_API_KEY`. Use the provider's documented base URL, not a guessed URL. The API key must never be committed.
4. Wait for the Space build to complete, then submit a simple JSON task. Review provider terms, rate limits, cost and data retention before sharing the public demo.
5. Add the Space URL to the GitHub repository About panel and README only after it works end-to-end.

Hugging Face notes that Spaces are Git repositories and rebuild on each pushed commit. Compute and hardware availability/plan requirements can change; verify the current Space plan before promising free hosting. Do not embed private inference credentials in the frontend.
