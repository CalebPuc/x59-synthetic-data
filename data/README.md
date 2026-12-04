# Data

- `x59/metadata.csv`, `x59/review.csv`, `x59/manifest.csv`: every NASA X-59 photo considered, the curation
  decision and reason for each, and the final train_pool / val / test / ood split. Built by `src/x59_data.py`
  (see `docs/data_curation.md`). The images themselves (`x59/raw/`) are re-downloaded with
  `python -m src.x59_data download`; they are courtesy of NASA (NASA Image and Video Library).
- `fgvc/`: FGVC-Aircraft, downloaded automatically by torchvision (`scripts/setup_env.sh`).
- `synthetic/`: generated X-59 images (`src/generate.py`, `src/clip_filter.py`).
