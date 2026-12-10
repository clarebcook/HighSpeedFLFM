# DIC Comparisons

Scripts comparing our optical flow tracking (SDV) with 2D digital image correlation (DIC), recreating supplemental figures 9 and 10.

DIC was performed with [SUN-DIC](https://github.com/gventer/SUN-DIC) on a single perspective view (camera 2) of each strike video. Both of SUN-DIC's reference strategies were tested: "Absolute", where each frame is compared to the first frame, and "Relative", where each frame is compared to the previous frame. For each strike, the DIC region of interest tightly bounds the pre-selected optical flow points, and the DIC grid spacing equals the mean nearest-neighbor distance between those points. Each optical flow point is then compared with the nearest DIC grid point. Both methods were run over a range of window (subset) sizes, and the processing time was recorded.

## Strikes

| Specimen | Strike | Frame rate | In paper |
| --- | --- | --- | --- |
| `20240507_OB_1` | 5 | 100 kHz | |
| `20240507_OB_2` | 7 | 100 kHz | Used in Figure S9 |
| `20251031_OB_2` | 9 | 200 kHz | Used in Figure S10 |
| `20251031_OB_2` | 10 | 200 kHz | |

## Contents

| File | Description | Environment |
| --- | --- | --- |
| `display_DIC_comparison.ipynb` | Recreates the DIC comparison figure for a chosen strike | `hsflfm_cpu` |
| `extract_frames.ipynb` | Saves the camera 2 view of each strike video as PNG frames for SUN-DIC | `hsflfm_cpu` |
| `process_SDV.ipynb` | Runs optical flow tracking at several window sizes | `hsflfm_cpu` |
| `process_DIC.ipynb` | Runs SUN-DIC at several subset sizes, for both reference strategies | SUN-DIC (see below) |

**Only `display_DIC_comparison.ipynb` is needed to recreate the figures.** The extracted frames and the processed results are included in our released dataset. The other three scripts are provided to show how those results were produced.

## Data

These scripts use the `DIC_comparison` folder from our released dataset, which should be placed inside `home_directory` (set in `hsflfm/config.py`). No other changes to `config.py` are needed. The optical flow points are read from the pre-alignment results already included in the main dataset (`results/pre_alignment_results` and `results/megahertz_video_dataset`). See the `README.md` inside `DIC_comparison` for a description of each file.

The two processing scripts write new results to `DIC_comparison/results_reprocessed` by default, so the released results are not overwritten. To display reprocessed results, set `results_folder` in `display_DIC_comparison.ipynb` to that folder.

## Optional: installing SUN-DIC to reproduce the DIC processing

SUN-DIC is **not** required to recreate the figures. It is only needed to run `process_DIC.ipynb`.

SUN-DIC requires Python 3.12 or later, and the `hsflfm_cpu` environment uses Python 3.11, so SUN-DIC must be installed in a separate environment. Our results were produced with SUN-DIC version 0.0.37:

```
conda create -n sundic python=3.12
conda activate sundic
pip install SUN-DIC==0.0.37 scipy
```

Then open `process_DIC.ipynb` in the `sundic` environment. Because this environment does not include the `hsflfm` package, **set `home_directory` in the first cell of `process_DIC.ipynb` to the same folder as `home_directory` in `hsflfm/config.py`** before running it.

See the [SUN-DIC repository](https://github.com/gventer/SUN-DIC) for documentation and alternative installation options. SUN-DIC uses the `ray` library for parallel processing, and the SUN-DIC documentation notes that `ray` may not yet support the newest Python releases on Windows. If the installation fails because of `ray`, try a slightly older Python version.

Processing times depend on hardware, so reprocessed times will differ from the released values.
