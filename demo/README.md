# Demo

`demo.ipynb` processes one trap-jaw ant strike and displays the 3D results. Everything it needs is in this folder, so **the full dataset does not need to be downloaded**.

## Running the demo

1. Set up the environment, following the main `README.md`.
2. Open `demo.ipynb`, select the `hsflfm_cpu` environment, and run all cells.

### Config file

`home_directory` in `hsflfm/config.py` must point to `demo_data`. This is the default, so no changes are needed if you have not edited this file. 

If you previously changed `home_directory` to point to downloaded data, change it back before running the demo: 

```python
home_directory = (Path(__file__).resolve().parents[1] / "demo" / "demo_data").as_posix()
```

## Expected output

- A message confirming that the processed results match the expected results
- Plots of the x, y, and z displacement of 54 tracked points over time
- A video frame with arrows showing the 3D displacement of each point
- An interactive 3D model of the ant head, showing the z displacement of each point

## Expected run time

The full notebook should take less than 1 minute to run on a typical desktop computer, without a GPU: 

- Importing the package: about 10-20 seconds, and possibly longer the first time
- Processing the video: about 2 seconds
- Displaying the results: a few seconds

## Contents

- `demo.ipynb`: the demo notebook
- `expected_results_20240506_OB_6_strike_4.json`: the expected results for the shortened video, used to check the output
- `demo_data`: the input data, organized in the same way as our full dataset: 

| Folder | Contents |
| --- | --- |
| `data` | The metadata and calibration information, and the first 40 frames of the video for strike 4 of specimen 20240506_OB_6 |
| `results/pre_alignment_results` | The starting locations of the tracked points and the alignment of the ant head, used as the input for processing |
| `microCT_scan_files` | The 3D model of the ant head |

The video is saved with lossless compression. 
