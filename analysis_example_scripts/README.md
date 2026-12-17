This folder contains several scripts which re-create figures from the paper and other visualizations. These visualizations use results from processed videos, available in our released dataset (see main README for download information). More scripts and information will be added soon

See [Where to find the results in the manuscript](#where-to-find-the-results-in-the-manuscript) for a list of the quantitative results and the notebook that prints each one. 

## Contents

- `dataset_summary.ipynb`: Prints the numbers describing our datasets, including the number of strikes and ants, the types of strikes, and the number of tracked points. 
- `optical_specifications.ipynb`: Computes the optical specifications in Table 1 (magnification, resolution, angular range, field of view, and depth of field) from the calibration files and depth of field images in our released dataset. 
- `condensed_results.ipynb`: Includes aggregate results from all videos plotted together to show spatial patterns. This will recreate results from Figures 5 and 6 and the cross section in Figure 1, D, in addition to other visualizations. 
- `mandible_direction_comp.ipynb`: Compares strikes performed with different mandible orders. This recreates supplemental figures 8 and 9. 
- `temporal_response.ipynb`: Plots displacement, velocity, acceleration, and jerk profiles for various regions of the ant gena. Recreates Figure 7, A, B, D, and E, and supplemental figure 10. 
- `megahertz_plots.ipynb`: Plot example results from video acquired at 1MHz. Recreates supplemental figure 7. 
- `six_lens_plots.ipynb`: Plots example results from videos acquired with six viewpoints instead of three, including the tracked points and optical flow in each viewpoint and the resulting 3D displacements. These results are not shown in the paper. 
- `plot_individual_results.ipynb`: Creates visualizations for individual strike videos. Recreates Figure 4. 
- `ground_truth_tests`: folder with scripts and instructions for processing and displaying the ground truth testing results (supplemental figure 3 and 4). 
- `DIC_comparisons`: folder with scripts comparing our optical flow tracking with digital image correlation (DIC), recreating the DIC comparison supplemental figures (Figs. S5 and S6).
- `Figure_7C_statistics`: folder with scripts for computing each strike's peak displacement and peak velocity in the saddle region, and fitting a mixed-effects model to them. Recreates Figure 7C.

## Where to find the results in the manuscript

The tables below list the quantitative results in the manuscript, and the notebook and printed output where each one is found. To reproduce them: 

1. Download the full dataset and set `home_directory` in `hsflfm/config.py` (see the main README). 
2. Open the notebook and run all of the cells. The notebooks can be run in any order. 
3. Find the printed output listed in the table.

The notebooks use the processed results in our released dataset, so the videos do not need to be processed first. To reproduce the processing itself, see `processing_scripts`. 

Two notebooks need an extra step: 
- `Figure_7C_statistics/fit_displacement_velocity_model.ipynb` requires `statsmodels` (see the README in that folder). 
- `ground_truth_tests/display_figure_S3.ipynb` requires two changes to `hsflfm/config.py` (see the README in that folder). Change them back before running the other notebooks. 

### Dataset and tracked points

| Result | Value | Notebook | Printed output |
| --- | --- | --- | --- |
| Strikes and ants filmed | 329 strikes, 29 ants, 4–25 strikes per ant | `dataset_summary.ipynb` | "Strikes and ants" |
| Strikes at each frame rate | 321 at 100,000 fps, 8 at 50,000 fps | `dataset_summary.ipynb` | "Strikes by frame rate" |
| Strikes of each type | simultaneous 15.2%, left first 26.7%, right first 26.4%, left only 21.9%, right only 9.7% | `dataset_summary.ipynb` | Strike type table |
| Strikes involving the left mandible | 297 strikes, 26 ants | `dataset_summary.ipynb` | Below the strike type table |
| Strikes in the megahertz dataset (Figure S7) | 8 at 1,000,000 fps, 3 at 200,000 fps | `dataset_summary.ipynb` | "Megahertz dataset" |
| Points tracked per strike | 43 on average, 24–61 | `dataset_summary.ipynb` | "Tracked points and error threshold" |
| Points discarded by the error threshold | 17.7% | `dataset_summary.ipynb` | "Tracked points and error threshold" |
| Videos with a raised error threshold | 34 of 329, raised to 0.0015–0.0074 pixels<sup>2</sup> | `dataset_summary.ipynb` | Last cell |

### Optical specifications (Table 1)

The experimental values in Table 1 are from the calibration for the ground truth tests (six viewpoints, October 15, 2025), the row `ground_truth_tests` in the table printed by `optical_specifications.ipynb`. The notebook also prints the values for each day of data collection. 

| Result | Value | Notebook | Printed output |
| --- | --- | --- | --- |
| Magnification | 2.38 | `optical_specifications.ipynb` | Specifications table |
| x-y resolution | 21.8 µm | `optical_specifications.ipynb` | Specifications table |
| *z* resolution | 64.9 µm | `optical_specifications.ipynb` | Specifications table |
| Angular range | 16.9° × 33.7° | `optical_specifications.ipynb` | Specifications table |
| Field of view | 5.0 × 4.6 mm | `optical_specifications.ipynb` | Specifications table |
| Depth of field | 3.6 mm (mean of the six sub-images, 3.4–3.7 mm) | `optical_specifications.ipynb` | "Depth of field" |

### Spatial response

| Result | Value | Notebook | Printed output |
| --- | --- | --- | --- |
| Strikes and ants in Figures 5 and 6 | 297 strikes, 26 ants | `condensed_results.ipynb` | "Strikes involving the left mandible" |
| Largest average *z* displacement and its s.d. (Figure 6) | 15.5 µm, s.d. 7.7 µm | `condensed_results.ipynb` | "Region with the largest mean z displacement", below the Figure 6 plots |
| Largest s.d. in *z* displacement (Figure 6) | 10.2 µm | `condensed_results.ipynb` | Table below the Figure 6 plots |
| Strikes with points in both compared regions (Figure S9) | 263 of 329 | `mandible_direction_comp.ipynb` | "Strikes with a tracked point in both regions" |
| Displacement between regions, with the left mandible | mean 17.1 µm, maximum 47.8 µm, s.d. 9.0 µm | `mandible_direction_comp.ipynb` | "Displacement between the two regions" |
| Displacement between regions, right mandible only | 26 strikes, mean 2.7 µm, s.d. 1.7 µm | `mandible_direction_comp.ipynb` | "Displacement between the two regions" |
| Strikes and ants of each type in Figure S9 | 42 (12 ants), 83 (12), 49 (10), 63 (16), 26 (6) | `mandible_direction_comp.ipynb` | Strike type table |

### Temporal response

| Result | Value | Notebook | Printed output |
| --- | --- | --- | --- |
| Strikes and ants in Figure 7, and the strikes excluded | 271 strikes, 25 ants, 3–25 strikes per ant (8 and 18 strikes excluded) | `temporal_response.ipynb` | "Values reported in the manuscript" |
| Peak velocity | 0.34 ± 0.16 m/s | `temporal_response.ipynb` | "Values reported in the manuscript" |
| Peak positive and negative acceleration | (1.24 ± 0.59) × 10<sup>4</sup> and (−1.22 ± 0.56) × 10<sup>4</sup> m/s<sup>2</sup> | `temporal_response.ipynb` | "Values reported in the manuscript" |
| First positive and negative jerk peaks | (5.7 ± 2.5) × 10<sup>8</sup> and (−1.0 ± 0.49) × 10<sup>9</sup> m/s<sup>3</sup> | `temporal_response.ipynb` | "Values reported in the manuscript" |
| Strikes in the normalized plots (Figure 7, B, D, and E) | 212 strikes | `temporal_response.ipynb` | "Normalized peak values", with `normalize_this = True` (the default) |
| Strikes and ants in each region (Figure S10) | genal spring 271 (25 ants), anterior 220 (22), dorsal 194 (21), posterior 249 (23) | `temporal_response.ipynb` | Region table |
| Strikes and ants in each region, normalized (Figure S10) | genal spring 212 (24 ants), anterior 178 (21), dorsal 105 (19), posterior 93 (20) | `temporal_response.ipynb` | Region table |
| Peak velocity vs. peak displacement (Figure 7C) | slope 0.0235 ± 0.0006 m/s per µm, 95% CI 0.0223–0.0247, *z* = 38.0, *P* < 0.001 | `Figure_7C_statistics/fit_displacement_velocity_model.ipynb` | Below the model summary |
| Marginal and conditional R<sup>2</sup> (Figure 7C) | 0.88 and 0.93 | `Figure_7C_statistics/fit_displacement_velocity_model.ipynb` | Below the model summary |
| Strikes with no peak within the window (Figure 7C) | 3 strikes | `Figure_7C_statistics/generate_displacement_velocity_data.ipynb` | "Strikes with no local maximum" |

### Precision and comparison to DIC

| Result | Value | Notebook | Printed output |
| --- | --- | --- | --- |
| Error at 5 µs exposure (Figure S3) | *x* 0.66 ± 0.53 µm, *y* 1.23 ± 1.39 µm, *z* 3.34 ± 2.98 µm | `ground_truth_tests/display_figure_S3.ipynb` | Error table |
| Error at 10 µs exposure, used for the displacement precision in Table 1 | *x* 0.42 ± 0.35 µm, *y* 0.61 ± 0.45 µm, *z* 1.81 ± 1.42 µm | `ground_truth_tests/display_figure_S3.ipynb` | Error table |
| Optical flow processing time | 11 ms per frame | `DIC_comparisons/display_DIC_comparison.ipynb` | "Average processing time per frame" |
| DIC processing time | 0.3–1.3 s per frame | `DIC_comparisons/display_DIC_comparison.ipynb` | "Average processing time per frame" |
| DIC convergence with a 5x5 window (Figure S5) | absolute < 5%, relative 0% | `DIC_comparisons/display_DIC_comparison.ipynb` | "Converged data points" |
| DIC convergence with a 5x5 window (Figure S6) | absolute 57%, relative 53% | `DIC_comparisons/display_DIC_comparison.ipynb` | "Converged data points" |

`display_DIC_comparison.ipynb` shows one video at a time. It is set to the video in Figure S6 by default. For Figure S5, set `specimen_number, strike_number = "20240507_OB_2", 7`. 
