# Attribution

## AI development tools
The project **scaffolding** was generated with Claude (Anthropic): configuration, the NASA download and
curation pipeline (`src/x59_data.py`), data-loading classes, model and checkpoint loading, the experiment
loop, tuning and architecture-comparison stages, logging, analysis and plotting, cluster scripts, the
`tests/check_todos.py` checker and first drafts of the documentation. Each file says so in its header.
The project started as few-shot flower classification (Oxford Flowers-102); Claude regenerated the
scaffolding for the X-59 version.

The **10 core ML functions** (TODO 1–10, listed in STUDENT_GUIDE.md) were written by me, Caleb Pucylowski,
for the flower version and carried over unchanged (TODO 9's parameter renamed from `flower` to `name`).

*TODO: describe what you changed in the provided code, what you debugged on the cluster, what you decided
during manual review of the X-59 photos, and what you learned. The rubric gives points for a substantive
account.*

| File / function | What I wrote, changed or fixed |
|---|---|
| `src/data.py` → `build_transforms`, `sample_k_shot` | TODO 1, TODO 2 |
| `src/models.py` → `build_model` | TODO 3 |
| `src/evaluate.py` → `predict`, `compute_metrics` | TODO 4, TODO 5 |
| `src/train_classifier.py` → `train_step`, `EarlyStopper.update` | TODO 6, TODO 7 |
| `src/train_lora.py` → `diffusion_loss` | TODO 8 |
| `src/generate.py` → `make_images` | TODO 9 |
| `src/clip_filter.py` → `select_images` | TODO 10 |
| `data/x59/review.csv` | Manual review of the automatic curation decisions |

## Models, libraries and data
- Stable Diffusion v1.5 (`runwayml/stable-diffusion-v1-5`, CreativeML OpenRAIL-M) via `diffusers`
- CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) via `transformers`; embedding code follows HW7
- ResNet-18 and ViT-B/16 ImageNet weights via `torchvision`; LoRA via `peft`
- **X-59 photos:** courtesy of NASA, from the [NASA Image and Video Library](https://images.nasa.gov),
  used under the [NASA Images and Media Usage Guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/).
  The list of every photo used, with its NASA ID, is in `data/x59/manifest.csv`.
- **FGVC-Aircraft** (Maji et al., 2013, [arXiv:1306.5151](https://arxiv.org/abs/1306.5151)) via
  `torchvision.datasets.FGVCAircraft`, for non-commercial research use.

## Papers
- Kim et al., *DataDream: Few-shot Guided Dataset Generation*, ECCV 2024
- Trabucco et al., *Effective Data Augmentation With Diffusion Models*, ICLR 2024
- He et al., *Is Synthetic Data from Generative Models Ready for Image Recognition?*, ICLR 2023
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021
