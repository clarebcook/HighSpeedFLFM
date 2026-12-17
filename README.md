## Megahertz Fourier Light Field Microscopy  

This repository contains all the code associated with our new device, Ultrafast Light field Tracking and Recording Apparatus for Surface Deformation Velocimetry (ULTRA-SDV), which is described in a manuscript currently under review. 

## System requirements

This package does not require specialized hardware. It was tested under the following conditions: 

| Component | Version |
|---|---|
| Operating System | Windows 11 (version 25H2) |
| Development Environment | Visual Studio Code 1.130.0 |
| Package Manager | Miniforge/Conda 26.5.3 |
| Platform | Windows 64-bit (`win-64`) |
| Python | 3.11.15 |

## Environment and Installation 

We recommend running this code using a conda environment. The repository and environment can be set up using the following steps. 

1. Clone repository

```
git clone git@github.com:clarebcook/HighSpeedFLFM.git
cd HighSpeedFLFM
```

2. Set up the environment
```
conda install conda-build
conda env create -f environment.yml
conda activate hsflfm_cpu
conda develop .
```

Note that ``conda-build`` must be installed in the base environment to use the ``develop`` command. The full installation should be fast, within a couple minutes depending on connection strength. 

## Demo

After setting up the environment, run `demo/demo.ipynb`. It processes a short example video, checks the output against the expected results, and displays the 3D displacements. **No data needs to be downloaded.** `hsflfm/config.py` points to the demo data by default, so it only needs to be edited if it was previously changed to point to downloaded data. See `demo/README.md` for instructions, the expected output, and run time. 

## Downloading Data 
This is only needed to run the scripts outside of the demo. 

Our full dataset of trap-jaw ant snapping videos will be available prior to the publication of our manuscript. A partial dataset is temporarily available on Google Drive: 
https://drive.google.com/drive/folders/1ugZwc9GC4XBzgeqevQwpPMVN0A26MxRv?usp=drive_link

The partial dataset contains the processed 3D deformation results for all trap-jaw ant snapping videos mentioned in the manuscript, micro-CT scans needed for certain display and analysis scripts, and select raw videos needed to run the example processing scripts.  

### Setting up the config file for the full dataset

By default, `home_directory` in `hsflfm/config.py` points to the small demo dataset in this repository. **It must be changed to use the downloaded data:**

1. Download the data and place it in a folder on your computer. 
2. In `hsflfm/config.py`, replace the line that sets `home_directory` with the path to that folder:

```python
home_directory = "C:/path/to/downloaded_data"
```

3. Restart any notebooks that are already open, so that they use the new path. 

This should be the folder that directly contains `data`, `results`, and `microCT_scan_files`. Use forward slashes (`/`) in the path, including on Windows. To run the demo again later, change `home_directory` back to the default (see `demo/README.md`). 

We will add additional information here on how to organize future datasets for use with this repository. 

## Reproducing the results in the manuscript

The quantitative results in the manuscript are printed by the notebooks in `analysis_example_scripts`. After downloading the data and setting up the config file (see above), run the notebook listed for each result: 

| Results | Notebook in `analysis_example_scripts` |
|---|---|
| Number of strikes and ants, strike types, tracked points, and points discarded by the error threshold | `dataset_summary.ipynb` |
| Optical specifications (Table 1) | `optical_specifications.ipynb` |
| Spatial response (Figures 5 and 6) | `condensed_results.ipynb` |
| Comparison of strike types (Figures S8 and S9) | `mandible_direction_comp.ipynb` |
| Temporal response: velocity, acceleration, and jerk (Figures 7 and S10) | `temporal_response.ipynb` |
| Relationship between peak displacement and peak velocity (Figure 7C) | `Figure_7C_statistics/fit_displacement_velocity_model.ipynb` |
| Precision from the ground truth tests (Figure S3) | `ground_truth_tests/display_figure_S3.ipynb` |
| Comparison to DIC (Figures S5 and S6) | `DIC_comparisons/display_DIC_comparison.ipynb` |

**`analysis_example_scripts/README.md` lists each individual result, its value, and where it is printed.**

## Navigating repository
In addition to the demo, this folder contains three subfolders of user-friendly scripts: 'calibration_scripts', 'processing_scripts', and 'analysis_example_scripts'. Each folder contains an individual README describing how to use the scripts. The underlying code package is inside the 'hsflfm' subfolder. When using our released dataset, the scripts in each subfolder are independent. For new datasets, calibration must be performed first, followed by processing and then analysis. 

'calibration_scripts' contains the necessary code for establishing the stereo relationship between the perspective views and only needs to be performed once for a given hardware setup (in practice, calibration was performed each day the device was used, to account for potential movement). 'processing_scripts' outputs the 3D motion vectors for tracked points, and 'analysis_example_scripts' contains example visualizations and analysis of the 3D results, including re-creating figures from our ULTRA-SDV manuscript. 

> **After the demo:** With the full dataset downloaded, we recommend running 'processing_scripts/process_from_pre_alignment.ipynb' to assess processing speed, and the .ipynb files in 'analysis_example_scripts' to view results. These scripts can be run in any order. 


