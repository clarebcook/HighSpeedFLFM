This folder contains several scripts which re-create figures from the paper and other visualizations. These visualizations use results from processed videos, available in our released dataset (see main README for download information). More scripts and information will be added soon

## Contents

- `condensed_results.ipynb`: Includes aggregate results from all videos plotted together to show spatial patterns. This will recreate results from Figures 5 and 6 and the cross section in Figure 1, D, in addition to other visualizations. 
- `mandible_direction_comp.ipynb`: Compares strikes performed with different mandible orders. This recreates supplemental figures 6 and 7. 
- `temporal_response.ipynb`: Plots displacement, velocity, acceleration, and jerk profiles for various regions of the ant gena. Recreates and Figure 7, A and supplemental figure 8. 
- `megahertz_plots.ipynb`: Plot example results from video acquired at 1MHz. Recreates supplemental figure 5. 
- `six_lens_plots.ipynb`: Plots example results from videos acquired with six viewpoints instead of three, including the tracked points and optical flow in each viewpoint and the resulting 3D displacements. These results are not shown in the paper. 
- `plot_individual_results.ipynb`: Creates visualizations for individual strike videos. Recreates Figure 4. 
- `ground_truth_tests`: folder with scripts and instructions for processing and displaying the ground truth testing results (supplemental figure 3 and 4). 
- `DIC_comparisons`: folder with scripts comparing our optical flow tracking with digital image correlation (DIC), recreating the DIC comparison supplemental figures (Figs. S9 and S10).
- `Figure_7C_statistics`: folder with scripts for computing each strike's peak displacement and peak velocity in the saddle region, and fitting a mixed-effects model to them. Recreates Figure 7C. 