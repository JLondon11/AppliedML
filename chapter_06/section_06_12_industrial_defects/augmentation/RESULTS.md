# VisA few-shot synthetic defect augmentation

Executed run: https://github.com/JLondon11/AppliedML/actions/runs/50004101649

Five repeated custom splits per category; 100 normal and 10 authentic defective training images per split. The augmentation adds 100 intensity-perturbed normal images as positives. Oversampling repeats the ten authentic positives eleven times. Evaluation uses remaining authentic defective images and official test normal images.

| Category | Real AUROC | Oversampled AUROC | Synthetic AUROC | Real AP | Oversampled AP | Synthetic AP |
|---|---:|---:|---:|---:|---:|---:|
| candle | .959089 | .956378 | .936889 | .958254 | .955839 | .934660 |
| capsules | .762667 | .757889 | .730778 | .811154 | .807877 | .794112 |
| pcb1 | .918933 | .911378 | .785911 | .912416 | .903607 | .771333 |

The tested perturbation method reduces mean AUROC and AP in all three categories. This is not evidence against all generative augmentation. The official test positives were repartitioned for few-shot training; this is not the official VisA benchmark. Repeated splits overlap, so their means are descriptive, not independent inferential replicates. The synthetic examples are intensity perturbations, not GAN or diffusion outputs. No causal mechanism for the performance degradation was established.

Dataset: Zou et al., Spot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation, ECCV 2022.
