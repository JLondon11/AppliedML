# VisA authentic industrial anomaly benchmark
Run: https://github.com/JLondon11/AppliedML/actions/runs/50002045668
Artifact: https://github.com/JLondon11/AppliedML/actions/runs/50002045668/artifacts/17091817937
GitHub artifact SHA256: 3821a235065810d2bf9217e2d16d353697009a0087a1500ff6f7ace4bb43a3a5
Source: successful job 154130440035 stdout.
| Category | Model | Train | Test | Positive | AUROC | AP |
|---|---|---:|---:|---:|---:|---:|
| candle | PCA | 900 | 200 | 100 | .7909 | .8099241598854845 |
| candle | contrast | 900 | 200 | 100 | .4907000000000001 | .48026629920662817 |
| capsules | PCA | 542 | 160 | 100 | .6356666666666667 | .7481162354950148 |
| capsules | contrast | 542 | 160 | 100 | .5973333333333334 | .7468341210025508 |
| pcb1 | PCA | 904 | 200 | 100 | .8189 | .8023330461508147 |
| pcb1 | contrast | 904 | 200 | 100 | .5434000000000001 | .5617212882033071 |
Scope: image-level anomaly detection, not synthetic defect augmentation efficacy or quantitative pixel localization. Artifact inspection and manuscript integration pending.
Dataset citation: Zou et al., Spot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation, ECCV 2022.
