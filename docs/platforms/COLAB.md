# Run or review FrameLang on Google Colab

For the core library, use a CPU runtime:

```python
!git clone https://github.com/verdic28/framelang.git
%cd framelang
!python -m pip install -e ".[dev]"
!pytest -q
!python examples/quickstart.py
```

For the historical v10.0/v10.1 model audit, the supplied `research/originals/` scripts were authored for preloaded notebook globals / GPU-backed runtimes. Read the entire source before executing it; pin package versions, configure model access, check GPU memory and review generated code execution. The scripts are retained as experimental provenance, not as a turnkey universal Colab notebook.
