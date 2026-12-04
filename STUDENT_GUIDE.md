# Status of the 10 core functions

All 10 core machine-learning functions were written by Caleb in the flower version of this project and carried
over unchanged to the X-59 version (only TODO 9's parameter was renamed from `flower` to `name`). Check them
any time, with no GPU needed:
```bash
python -m tests.check_todos        # all 10
python -m tests.check_todos 3      # just TODO 3
```

| # | File → function | What it does | You did this in |
|---|---|---|---|
| 1 | `data.py` → `build_transforms` | Random augmentation for training photos | HW4 data prep, lecture 6 |
| 2 | `data.py` → `sample_k_shot` | Picks the k real X-59 photos, reproducibly | — (plain Python) |
| 3 | `models.py` → `build_model` | Pretrained ResNet-18 with a new 10-class head | **HW4 Part 2 Task 2** |
| 4 | `evaluate.py` → `predict` | Runs the model over a dataset and collects predictions | HW4 evaluation loop |
| 5 | `evaluate.py` → `compute_metrics` | Accuracy, macro-F1, per-class and worst-class recall | Lecture 3 (metrics) |
| 6 | `train_classifier.py` → `train_step` | One forward/backward/update step | HW3/HW4 training loops |
| 7 | `train_classifier.py` → `EarlyStopper.update` | Keeps the best model; decides when to stop | HW6 early stopping idea |
| 8 | `train_lora.py` → `diffusion_loss` | The diffusion training loss: noise → predict → MSE | **HW7 Part 1 Task 4** |
| 9 | `generate.py` → `make_images` | Calls Stable Diffusion with prompts, guidance and seeds | **HW7 Part 2 Task 2** |
| 10 | `clip_filter.py` → `select_images` | Keeps only generated images CLIP agrees show the X-59 | HW7 Part 2 Task 1 |

## Still to write (not code)
- [ ] **TODO 1 comment** in `data.py`: one sentence on why there's no hue jitter or vertical flip.
- [ ] **README:** Evaluation (paste tables, explain the figures) and Design Decisions, with evidence.
- [ ] **ATTRIBUTION.md:** what you wrote, changed, debugged and learned.
- [ ] **Videos:** demo (3–5 min, no code) and technical walkthrough (5–10 min) in `videos/`.
- [ ] **Self-assessment** (at most 15 Machine Learning rubric items, with evidence) and reflection.

## Things worth explaining in the README and walkthrough
- **TODO 1:** why no hue jitter (an X-59's paint scheme is part of what identifies it) and no vertical flip.
- **TODO 7:** why a *copy* of the weights is needed.
- **TODO 8:** why the model predicts the *noise* and not the clean image; why timesteps are random.
- **TODO 9:** what the guidance scale trades off (you answered this in HW7).
- **TODO 10:** why reject generated images that look more like another aircraft than the real X-59 photos.
- **Data:** why the FGVC banner is cropped, and why splits are grouped by photo shoot.
