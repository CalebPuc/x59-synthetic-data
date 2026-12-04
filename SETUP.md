# Setup (Duke CS OnDemand cluster)

Tested target: RTX 2080 Ti (11 GB), Python 3.10, the versions in `requirements.txt` (matching the HW7 table).

1. **Get the code:** clone your GitHub repo (or upload and unzip it through OnDemand **Files**), then
   `cd x59-fewshot`.
2. **Set up once** (about 20 minutes; downloads about 8 GB: FGVC-Aircraft, Stable Diffusion, CLIP,
   ResNet-18 and ViT weights):
   ```bash
   bash scripts/setup_env.sh
   ```
   If you get "disk quota exceeded," add `export HF_HOME=/path/with/space` to `~/.bashrc` and rerun.
3. **Every new terminal:** `source ~/x59-env/bin/activate`. In Jupyter, pick the "X-59 Project" kernel.
4. **Build the X-59 dataset** (login node is fine, no GPU needed; about 10 minutes):
   ```bash
   python -m src.x59_data download     # NASA Image and Video Library API -> data/x59/raw/
   python -m src.x59_data curate       # writes data/x59/review.csv and data/x59/review/sheet_*.jpg
   ```
   Open each `data/x59/review/sheet_*.jpg`. Every thumbnail shows its row number and the automatic decision
   (green = keep, blue = ood render, red = exclude). Wherever it's wrong, type `keep`, `exclude` or `ood` in
   the `keep` column of that row in `data/x59/review.csv`. Keep only real photos showing the whole aircraft.
   Then:
   ```bash
   python -m src.x59_data split        # writes data/x59/manifest.csv and docs/data_curation.md
   ```
   It warns if the train pool has fewer than 20 photos or the test set fewer than 15.
5. **Check the code:** `python -m tests.check_todos` (all 10 PASS), then
   `python -m src.analyze --show_classes` and open `results/figures/class_check.png`.
6. **Quick GPU test** in an OnDemand Jupyter terminal (GPU session):
   ```bash
   python -m src.train_classifier --shots 5 --max_steps 100
   python -m src.train_lora --shots 5 --steps 20
   rm -rf models/lora/k5 results/runs.jsonl   # delete test outputs so real jobs don't skip them
   ```
7. **Run everything** from a login-node terminal (`ssh <netid>@login.cs.duke.edu`):
   ```bash
   sinfo                                                    # confirm the GPU partition name (edit -p in scripts/*.sbatch)
   sbatch scripts/1_train_loras.sbatch                      # prints a job id, e.g. 1001
   sbatch --dependency=afterok:1001 scripts/2_generate.sbatch     # e.g. 1002
   sbatch --dependency=afterok:1002 scripts/3_experiments.sbatch
   squeue -u <netid>                                        # monitor; output is in logs/
   ```
   Every stage skips finished work, so resubmit a job if it times out. Expected time on one 2080 Ti: LoRAs
   about 1–2 hours, generation about 2 hours, experiments about 10–14 hours (resubmit once if needed).

**For graders without a GPU:** `python -m tests.check_todos` runs on a CPU in under a minute. The trained
LoRA weights are in `models/lora/`, the curated photo list in `data/x59/manifest.csv`, and every run's
results in `results/runs.jsonl`.
