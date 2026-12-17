# KITTI 2015 conditional disparity baseline
Run https://github.com/JLondon11/AppliedML/actions/runs/50000331037
Artifact https://github.com/JLondon11/AppliedML/actions/runs/50000331037/artifacts/17090992736
GitHub-reported artifact SHA256: 6471c0b04d2044c7032ed7a2c5c867c7a2d8382b88fbcaa149806ad39bcadb4f
160 train scenes, 40 test scenes. Job 154124786036 reported:
| Model | Scene-mean RMSE | Scene-mean MAE | Scene-mean D1 fraction |
|---|---:|---:|---:|
| Mean | 17.974097564948167 | 15.028519158614063 | 0.8879527307785983 |
| Ridge | 10.805064716505912 | 8.041171439283351 | 0.7067427560319668 |
D1 uses absolute error >3 pixels AND relative error >5%. This is a single-image conditional disparity baseline, not stereo matching, synthetic augmentation, or safety validation. Artifact contents not independently inspected yet.
