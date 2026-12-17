from pathlib import Path

# Specify the location of the video files
# and the metadata file. 
# the formatting of the metadata file is important for correctly loading videos 

# By default, this points to the small demo dataset included in this repository.
home_directory = (Path(__file__).resolve().parents[1] / "demo" / "demo_data").as_posix()

# To use the full dataset, replace the line above with the path to the downloaded data, e.g. 
# home_directory = "C:/path/to/downloaded_data"

data_folder = home_directory + '/data'
metadata_filename = "data/metadata.csv" # name of the filename within the home directory 

# values for ground truth testing (see analysis_example_scripts/ground_truth_tests/README.md): 
# data_folder = home_directory + '/ground_truth_tests' 
# metadata_filename = "ground_truth_tests/metadata_ground_truth.csv" # name of the filename within the home directory 
