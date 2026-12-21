# Copy this Dockerfile and app.py to the root of a Hugging Face Docker Space,
# and upload the FrameLang repository files (pyproject.toml, src/, etc.) too.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
WORKDIR /app
COPY . /app
RUN python -m pip install --no-cache-dir . "gradio>=5.0"
EXPOSE 7860
CMD ["python", "app.py"]
