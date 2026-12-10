# Ground Truth Tests

Scripts for processing and displaying the ground truth test results, recreating **Supplemental Figures S3 and S4**.

The ground truth videos were recorded at 1000 fps while a trap-jaw ant head was translated on a motorized stage at a known speed. See the supplemental figures for full experimental details.

## Contents

| File | Description |
| --- | --- |
| `prepare_ground_truth_results.ipynb` | Processes the ground truth videos |
| `display_figure_S3.ipynb` | Recreates Supplemental Figure S3 |
| `display_figure_S4.ipynb` | Recreates Supplemental Figure S4 |

## Configuration

Before running these scripts, update two values in `hsflfm/config.py`. Keep `home_directory` pointing to the folder that contains the files downloaded from our online repository, and set:

```python
data_folder = home_directory + '/ground_truth_tests'
metadata_filename = "ground_truth_tests/metadata_ground_truth.csv"
```
