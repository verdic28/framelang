# Publish the audit on Kaggle

`benchmarks/notebooks/FrameLang_v10_1_Evidence_Review.ipynb` is a lightweight evidence-review notebook. It displays the supplied reports and chart; it **does not reproduce model inference**. The original inference/audit scripts are under `research/originals/` and require the model, tokenizer, GPU environment and dependencies described in those scripts.

1. Sign in to Kaggle and choose Create → New Notebook. Kaggle supports Jupyter notebooks and sequential scripts; see the [Kaggle notebooks guide](https://www.kaggle.com/docs/notebooks).
2. Upload the evidence-review notebook and the `benchmarks/results/` plus `assets/` files as notebook input data, or clone/download the repository in a notebook session where internet access is permitted by the competition/account settings.
3. Run all cells and inspect the displayed metrics and caveats.
4. Save a version and publish/share the notebook publicly only after confirming the data is present and the output is reproducible.
5. In the notebook introduction, distinguish the supplied v10.1 audit from a new reproduction. Link the GitHub repository after it is public.

For a full model rerun, configure GPU acceleration, model access, a pinned environment, exact sampling settings and the hidden/public task fixtures. Do not call a static report viewer a reproduction.
