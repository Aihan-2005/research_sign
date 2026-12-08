# Persian sign-language alignment research

This project studies how Persian subtitle cues line up with continuous signing video. It includes tools to check input timing, extract or load pose and visual features, propose sentence boundaries, align subtitle text and evaluate results against reference annotations. The installable Python package is in [Lab_project/sea_starter](Lab_project/sea_starter).

## Start with the input audit

Use Python 3.10 or later. From the repository root:

```sh
cd Lab_project/sea_starter
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
persian-sea-preflight --help
```

Review [baseline.yaml](Lab_project/sea_starter/configs/baseline.yaml) and point the input paths at your videos, subtitle files and video-ID list. From the package directory, run:

```sh
persian-sea-preflight --config configs/baseline.yaml --report preflight.json
```

The report helps identify timing or input mismatches before feature extraction and training. The configuration distinguishes raw subtitles, independently labeled ground truth, model checkpoints and output directories.

## Choose an experiment

- **Subtitle alignment.** Inspect the [alignment package](Lab_project/sea_starter/src/persian_sea/alignment) for costs, dynamic programming, semantic alignment and timing policies.
- **Sentence boundaries and video–text learning.** Choose an experiment from the [configurations](Lab_project/sea_starter/configs) and use its corresponding [script](Lab_project/sea_starter/scripts).
- **Evaluation.** Use the package entry points listed in [pyproject.toml](Lab_project/sea_starter/pyproject.toml) for segment, alignment and video–text evaluation. Run `python -m pytest tests` from the package directory for implementation checks.
