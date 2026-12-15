# FinBERT generalization from PhraseBank to FiQA

This repository reproduces the experiments in [Evaluating FinBERT's Generalization in Financial Sentiment Analysis](paper/report.pdf). We fine-tune general BERT and FinBERT on identical Financial PhraseBank data and evaluate on the held-out PhraseBank split and on FiQA. Model selection uses PhraseBank validation macro-F1. FiQA is reserved for evaluation. The final configurations specify 220 training runs in round 1 and 2,500 in round 2, including linear heads, an MLP head, and LoRA.

## Environment

Use Python 3.11 and the exact versions in `requirements-lock.txt`. The setup scripts create the `finsent` conda environment and install a PyTorch wheel for the chosen platform. Round 1 used CUDA 12.6. Round 2 used CUDA 13.0. To select CUDA 13.0 on Linux, run `bash setup_env.sh cu130`. The CPU environment is suitable for data preparation and tests.

```powershell
powershell -ExecutionPolicy Bypass -File setup_env.ps1
```

```bash
bash setup_env.sh
```

Use the Python executable printed by setup or activate `finsent`. To run the tests, use `python -m pytest -q tests`. `python scripts/fetch_models.py` prefetches both pretrained checkpoints at the revisions pinned in the configs.

## Rebuild the frozen data

Run these commands from the repository root:

```bash
python scripts/download_data.py
python scripts/prepare_data.py --stage finalize --mode review
python scripts/make_subsets.py --config configs/round2.yaml
```

The downloader fetches the three upstream files and checks the SHA-256 values in [`configs/data.yaml`](configs/data.yaml). The original financial text and the full processed manifest are generated locally. The committed `data/review/near_dup_review.csv` records the 144 manual pair decisions by source ID. It contains no source text. To generate a new candidate sheet with source text, use `--stage candidates --review-dir local-review` to keep it outside the tracked decision file.

Compare the regenerated `split_hashes.json` to the committed copy. The PhraseBank split contains 3,843 training, 480 validation, and 481 test sentences. FiQA contains 1,099 retained examples, including 1,051 primary examples and 48 multi-target headlines used for a secondary check. The base data version is `da44f5e2aec4`. Round 2 adds `99854a63` for the committed per-seed training subsets. The hash uses LF line endings on every platform.

Financial PhraseBank is distributed by the [dataset provider](https://huggingface.co/datasets/takala/financial_phrasebank) under CC BY-NC-SA 3.0. The FiQA Task 1 files come from the [dataset mirror](https://github.com/dayanfcosta/fiqa-2018-task1/tree/master/datasets) specified in the config. Dataset terms remain separate from the source code. The repository keeps source IDs, decisions, and hashes for reproducibility.

## Train and evaluate

The commands below use the final grids from the paper. Add `--dry-run` to a training command to inspect its grid, or use `--only seed=42` to run a slice. Keep the configs and frozen data fixed when resuming or combining runs. Changing settings that define an experiment can invalidate cached runs. The paper describes the differences in training and bootstrap methods between rounds.

```bash
# Round 1
python scripts/run_experiments.py
python scripts/evaluate.py
python scripts/summarize.py
python scripts/secondary.py

# Round 2
python scripts/run_experiments.py --config configs/round2.yaml
python scripts/evaluate.py --config configs/round2.yaml
python scripts/summarize.py --config configs/round2.yaml
python scripts/secondary.py --config configs/round2.yaml
python scripts/tokenization_stats.py --config configs/round2.yaml
python scripts/probe_check.py --config configs/round2.yaml
```

Checkpoints, predictions, and summaries are generated under `outputs/` and `reports/`. The two original rounds ran on different GPUs. In particular, the high learning rate LoRA diagnostic is sensitive to the machine.

## Verify the manual error analysis

```bash
python scripts/a4_analyze.py public
```

This recomputes Cohen's kappa, its bootstrap interval, and the paper's error counts from the 181 frozen items in `data/annotations/a4_labels.csv`. Each row includes the example ID, sample membership, both annotator labels, and the adjudicated label. The frozen inputs preserve the observations from the original model runs. Full worksheets containing source text and annotator notes are withheld from the public repository. With authorized access to those worksheets, the original validation and table commands are `python scripts/a4_analyze.py check` and `python scripts/a4_analyze.py table`. The `check` command refuses to overwrite an adjudication workbook with completed decisions. The annotation protocol and changes are described in Appendix B of the paper. The [public annotation rules](docs/A4_guidelines.md) preserve the original decision rules with dataset examples omitted. After regenerating the error samples, `python scripts/a4_build_annotation_sheet.py` followed by `python scripts/a4_make_sheet_xlsx.py` creates a new blank workbook. New model runs may sample different errors, so their new annotations should not be substituted for the frozen labels when checking the paper's original table.

## Build the paper

The repository includes the exact figure and table files used by the report so it can be compiled without access to model predictions. With a LaTeX distribution installed, run `latexmk -pdf report.tex` from `paper/`, or use `tectonic report.tex` there.

To regenerate the figures and tables after training and analysis, run the following from the project root:

```bash
python scripts/collapse_check.py
python scripts/report_tables.py
python scripts/report_figures.py
```

The collapse check reruns the high learning rate LoRA diagnostic used by `report_tables.py`. The new counts can differ by hardware. The manual error table is embedded in `report.tex` and can be checked using the public annotation command above.
