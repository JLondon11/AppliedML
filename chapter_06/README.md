# Chapter 6 application experiments

Install with `python -m pip install -r chapter_06/requirements.txt`. Run each section's `experiment.py` using Python with a noninteractive Matplotlib backend (`MPLBACKEND=Agg`). Outputs are written in the section directory. These dependency versions were observed in the local environment; clean-environment reproduction is pending.

- 6.5: RDKit NCI first_5K.smi; character-context molecular generation. Expected valid counts: 144, 191, 270 of 2000 per order. Not therapeutic validation.
- 6.16: scikit-learn Wisconsin breast cancer and wine datasets; low-data augmentation.
- 6.18: statsmodels elnino; regional one-step temperature forecasts, not global fields.
- 6.20: scikit-image cell microscopy; Gaussian patch restoration, not diffusion.
- 6.22: statsmodels stackloss; small industrial process surrogate, not operational digital twin.

Seven other applications remain outstanding. Publication does not imply full scientific certification. Compare generated metrics against manuscript evidence before acceptance.
