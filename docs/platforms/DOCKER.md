# Run FrameLang in Docker

From the repository root:

```bash
docker build -t framelang:local .
docker run --rm framelang:local python -m framelang.cli validate examples/quickstart.fl
docker run --rm framelang:local python examples/quickstart.py
```

The default image is CPU-only and does not include a model server. For Ollama, run Ollama separately and provide a reachable host URL to the example. Do not expose model endpoints or environment secrets to untrusted networks.
