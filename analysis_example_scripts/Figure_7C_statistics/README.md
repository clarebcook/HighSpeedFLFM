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

- `peak_displacement_um`: the first local maximum, after the strike center, of the magnitude of the average displacement of the tracked points within the saddle region, in µm. If there is no local maximum within the window (130 µs after the strike center), the value at the last frame is used.
- `peak_velocity_m_per_s`: the maximum frame-to-frame change in that displacement magnitude, within the window and before the peak displacement. This is computed in µm per frame, which at 100,000 frames per second is in units of **10<sup>-1</sup> m/s**, despite the column name.

The saddle region trajectories are cached in `grid_8_3_trajectories.json` in the results folder. This file is included in the released dataset, so the notebook does not need to re-read every strike's results.

### Strikes with possible poor tracking in the saddle region

Two strikes, **20240502_OB_6 strikes 4 and 5**, appear to have poor tracking in the saddle region. They are included in `displacement_velocity_data.csv`, but their values should be treated with caution. They are shown in the last plot of `generate_displacement_velocity_data.ipynb`.

In both strikes, most of the tracked points outside the saddle region move sharply within about 10 µs of the strike center, as expected. The averaged saddle region displacement instead rises slowly and is still rising at the end of the window, so the last frame is used as the peak. It continues to rise for about 20 µs after the window, so the peak displacement is also underestimated (6.5 µm used vs. about 8 µm for strike 4, and 9.8 µm vs. about 11 µm for strike 5).

- **Strike 4:** the average comes from only two points, which disagree. One rises late, to about 14 µm, and has an error just below the threshold (0.00144 pixels<sup>2</sup>, with a threshold of 0.0015). The other stays below about 3 µm.
- **Strike 5:** the average comes from three points. One moves sharply at the strike center, to about 8 µm, but the other two rise gradually over more than 100 µs. All three have errors below the threshold (0.0007 to 0.0011 pixels<sup>2</sup>), so the error threshold does not flag this strike.

Alternatively, the tracking may be correct, and the saddle region may really move later than the rest of the head in these strikes. We do not have an explanation for such a delay.

The last plot also shows a third strike, 20240506_OB_6 strike 2. Its tracking looks normal: it rises sharply at the strike center and then plateaus without a clear peak, so the value at the last frame is representative.

## Statistics and plot

`fit_displacement_velocity_model.ipynb` fits a linear mixed-effects model of peak velocity against peak displacement, with a random intercept for each specimen:

```
peak_velocity ~ peak_displacement + (1 | specimen_number)
```

The model is fit with maximum likelihood (not REML) using `statsmodels`, and the marginal and conditional R<sup>2</sup> values are computed following Nakagawa & Schielzeth (2013). The plot shows each strike colored by specimen, the mean for each specimen sized by its number of strikes, and the fixed-effect regression line.

`statsmodels` is not included in the `hsflfm_cpu` environment. Install it with `pip install statsmodels` (or `conda install statsmodels`) before running the notebook.

`Displacement_vel_LMER_and_plot.r` fits the same model in R with `lme4`, and computes R<sup>2</sup> with `MuMIn::r.squaredGLMM`. It requires the R packages `lme4`, `lmerTest`, `MuMIn`, `dplyr`, and `ggplot2`.
