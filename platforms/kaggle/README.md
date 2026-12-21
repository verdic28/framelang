# Kaggle publishing guide

The repository's `benchmarks/notebooks/FrameLang_v10_1_Evidence_Review.ipynb` is a CPU-friendly notebook for inspecting the supplied historical JSON results. It does not load a model or claim to reproduce hidden-grader outcomes.

## Publish the evidence-review notebook

1. In Kaggle, create a new Notebook and use **File → Import Notebook** to upload the `.ipynb` file.
2. Add the FrameLang repository benchmark artifacts as a Kaggle Dataset (or attach them using Kaggle's supported input flow).
3. Ensure the two JSON files are placed under `benchmarks/results/`, or adjust `ROOT` in the first code cell to the attached dataset path.
4. Run all cells. The notebook should report the same stored pass counts as the report; it does not rerun model inference.
5. In the notebook description, label it **historical result review**. Do not title it as a fresh benchmark.

## Reconstruct the original inference experiment

The preserved scripts under `research/originals/` were run in a specific interactive environment and require reconstructing the model revision, tokenizer, notebook globals/checkpoint, hidden graders, Transformers version and GPU setup. They are not one-click portable. Use a fresh notebook, record every dependency and setting, and publish raw outputs even when tasks fail. Never upload API tokens or private data into a public notebook.
