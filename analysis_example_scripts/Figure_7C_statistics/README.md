# Figure 7C Statistics

Scripts recreating **Figure 7C**: peak velocity vs. peak displacement in the saddle region, for each strike, with a linear mixed-effects model fit across specimens.

## Contents

| File | Description | Language |
| --- | --- | --- |
| `generate_displacement_velocity_data.ipynb` | Computes the peak displacement and peak velocity of each strike and saves them to `displacement_velocity_data.csv` | Python (`hsflfm_cpu` environment) |
| `displacement_velocity_data.csv` | The output of `generate_displacement_velocity_data.ipynb`: one row per strike | |
| `fit_displacement_velocity_model.ipynb` | Fits the mixed-effects model and makes the Figure 7C plot | Python (needs `statsmodels`) |
| `Displacement_vel_LMER_and_plot.r` | The original R version of `fit_displacement_velocity_model.ipynb`, kept for reference | R |

**Only `fit_displacement_velocity_model.ipynb` is needed to recreate the figure**, since `displacement_velocity_data.csv` is included here. `generate_displacement_velocity_data.ipynb` shows how the CSV was produced.

## Generating the data

`generate_displacement_velocity_data.ipynb` uses the primary dataset (`results/complete_results_primary_dataset`) from our released dataset, which should be placed inside `home_directory` (set in `hsflfm/config.py`). It selects strikes recorded at 100,000 frames per second with tracked points in the saddle region (grid cell [8, 3]), and excludes strikes made with only the right mandible. For each strike, it computes:

- `peak_displacement_um`: the peak of the displacement magnitude, averaged over the tracked points within the saddle region, in µm.
- `peak_velocity_m_per_s`: the maximum frame-to-frame change in that displacement magnitude. This is computed in µm per frame, which at 100,000 frames per second is in units of **10<sup>-1</sup> m/s**, despite the column name.

The saddle region trajectories are cached in `grid_8_3_trajectories.json` in the results folder. This file is included in the released dataset, so the notebook does not need to re-read every strike's results.

## Statistics and plot

`fit_displacement_velocity_model.ipynb` fits a linear mixed-effects model of peak velocity against peak displacement, with a random intercept for each specimen:

```
peak_velocity ~ peak_displacement + (1 | specimen_number)
```

The model is fit with maximum likelihood (not REML) using `statsmodels`, and the marginal and conditional R<sup>2</sup> values are computed following Nakagawa & Schielzeth (2013). The plot shows each strike colored by specimen, the mean for each specimen sized by its number of strikes, and the fixed-effect regression line. It is saved as `displacement.pdf`.

`statsmodels` is not included in the `hsflfm_cpu` environment. Install it with `pip install statsmodels` (or `conda install statsmodels`) before running the notebook.

`Displacement_vel_LMER_and_plot.r` fits the same model in R with `lme4`, and computes R<sup>2</sup> with `MuMIn::r.squaredGLMM`. It requires the R packages `lme4`, `lmerTest`, `MuMIn`, `dplyr`, and `ggplot2`.
