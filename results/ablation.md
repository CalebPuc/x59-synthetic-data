| method     | what changes                                  | rare_f1       | rare_precision   | rare_recall   | accuracy      | macro_f1      | ood_render_recall   |
|:-----------|:----------------------------------------------|:--------------|:-----------------|:--------------|:--------------|:--------------|:--------------------|
| none       | baseline: real photos only                    | 0.786 ± 0.000 | 1.000 ± 0.000    | 0.647 ± 0.000 | 0.910 ± 0.003 | 0.906 ± 0.000 | –                   |
| oversample | + repeated real photos (classic augmentation) | 0.734 ± 0.133 | 1.000 ± 0.000    | 0.588 ± 0.166 | 0.907 ± 0.007 | 0.897 ± 0.008 | –                   |
| text       | + generated images, prompt only               | 0.826 ± 0.057 | 1.000 ± 0.000    | 0.706 ± 0.083 | 0.915 ± 0.003 | 0.909 ± 0.007 | –                   |
| lora       | + generator adapted to the real photos (LoRA) | 0.826 ± 0.057 | 1.000 ± 0.000    | 0.706 ± 0.083 | 0.917 ± 0.014 | 0.911 ± 0.018 | –                   |
| lora_clip  | + generated images filtered with CLIP         | 0.867 ± 0.000 | 1.000 ± 0.000    | 0.765 ± 0.000 | 0.927 ± 0.014 | 0.923 ± 0.013 | –                   |
