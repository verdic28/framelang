# Research and prototype provenance

`originals/` preserves the three uploaded prototype audit scripts: the v10.0 Kaggle audit, v10.0 Colab audit and v10.1 Kaggle hot-patch re-certification. They are retained for provenance and historical inspection. They are not imported by the Python package and are not a supported production API.

These scripts were authored for interactive notebook environments and depend on preloaded notebook globals, model/tokenizer objects, specific GPU libraries, and, for C++ tasks, a compiler. Do not expect them to run as standalone CPU tests without reconstructing their original environment.

The v10.1 patch reuses a saved v10.0 checkpoint and live model/tokenizer objects. A reproduction must therefore recover the original task definitions, baseline checkpoint, model revision, tokenizer, sampling settings, hidden graders, hardware and dependency versions. Merely running the patch file is not a fresh independent experiment.

See [`../benchmarks/README.md`](../benchmarks/README.md) for evidence boundaries, results and remaining failures. Historical numbers belong to the supplied prototype audit—not to FrameLang package version 0.1.1.
