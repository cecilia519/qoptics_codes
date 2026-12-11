'''
A script to compare two .npz files for similarity. 
Edit the file1 and file2 variable paths in main()

Adapted from ChatGPT by Cecilia Soroco
Initial version created Dec 03 2026


Future version updates:
- Data table (to be plot) comparing atom cycles per file. Ex for 100 atom cycles, have 100 data points, either 1 or 0 so we can know which atom cycles did not match (done, dec 11)

- Stop comparing files as soon as a difference is found, and mark the pair as 'different'
'''

import numpy as np
import csv
from pathlib import Path

######### EDIT HERE ONLY ############
## The first path is assigned to 'file1' and the second path is assigned to 'file2'
NPZ_PATH1 = Path('mock_dir_nums/mock_subfolder/0000_data.npz')
NPZ_PATH2 = Path('mock_dir_nums/mock_subfolder/0001_data.npz')
COURSE_GRAINED = True   # True for Yes/No answer to 'are the files different'. False for detailed description of differences
CSV = False             # True to save result to csv (helpful when course_grained=False)
#####################################


'''
Main program. Default values are course_grained=True and CSV=False. Will be overwritten by user input.

INPUTS: two file paths for 'path1' and 'path2' resp., T/F for 'course_grained', a file path name or False for 'csv'
'''
def main(path1 = NPZ_PATH1, path2 = NPZ_PATH2, course_grained=True, csv=False):
    result = compare_files(path1, path2, course_grained)
    if csv:
        write_to_csv(result, csv)

    
'''
INPUT: Nothing, but you should edit the file paths to each .npz file defined above. 
ASSUMES: assumes there is only one 'key' (it should be something like 'time_binning'). Also assumes all the data is binary.
EFFECT: goes through each key in the npz files and compares their values. 
If the files are identical, they will have the same keys (no more and no less), and each key will have the same value.
OUTPUT: if course_grained == True, returns T for identical and F for different
        else, returns list with more info about where the differences are
'''
def compare_files(path1, path2, course_grained):
    try:
        if not path1.suffix == '.npz' or not path2.suffix == '.npz':
            print('Not a .npz file. Ignoring.')
            return
        file1 = np.load(path1)
        file2 = np.load(path2)
        differences = []
    except Exception as e:
        print('Oops, could not load file. Check file path!')
        print(e)
        return
    else:
        # print(f"Comparing files at '{path1}' and '{path2}'")
        keys = extract_keys(file1, path1, file2, path2)
        for key in keys:
            og_entry1 = file1[key]
            og_entry2 = file2[key]
            if course_grained:
                num_differences = np.array_equal(og_entry1, og_entry2)  
                differences.append(num_differences)
            else:
                differences_over_spatial_bins = find_diffs(key, og_entry1, og_entry2)
                differences.append(differences_over_spatial_bins)
    return differences


'''
INPUT: Nested arrays corresponding to content of file1 ('og_entry1') and file2 ('og_entry2').
EFFECTS: Compares files pairwise and keeps a record of where the differences are
RETURNS: An array with the same structure as the files, but whose elements are 'True' when both files have the same element and 'False' otherwise
'''
def find_diffs(key, og_entry1, og_entry2):
    try:
        assert np.shape(og_entry1) == np.shape(og_entry2), 'File structures are not the same, there is a shape mismatch...'
    except AssertionError as e:
        print(e)
    else:
        differences = np.logical_xor(og_entry1, og_entry2).astype(int)
        return differences


'''
INPUT: two .npz files and their paths
EFFECT: opens the files and gets their keys (ie. dictionary key word). Looks at whether keys match.
OUTPUT: Sorted list of the keys contained in both npz files
'''
def extract_keys(file1, path1, file2, path2):
    keys1 = set(file1.files)
    keys2 = set(file2.files)
    Keys_only_in_file1 = keys1 - keys2
    Keys_only_in_file2 = keys2 - keys1
    if Keys_only_in_file1:
        print(f"Keys only contained in file '{path1}': {Keys_only_in_file1}")
    if Keys_only_in_file2:
        print(f"Keys only contained in file '{path2}': {Keys_only_in_file2}")
    keys = sorted(keys1 & keys2)  # actually there is probably only 1
    return keys


'''
INPUT: 3D nested array
EFFECTS: Saves nested array to csv with appropriate column/row labels, divided into sections
'''
def write_to_csv(array, filepath):
    # Writing to a CSV file
    fields = ['spatial bins', 'atom cycles', 'time bins']
    

    with open(f'{filepath}'+'.csv', 'w', newline='') as f:
        array = np.squeeze(np.array(array))
        a,b,c = np.shape(array)
        for i in range(b):
            f.write(f"Atom Cycle {i}")
            f.write("," + ",".join([f"Time bin_{j}" for j in range(c)]) + "\n")
            for j in range(a):
                row = ",".join(map(str, array[j, i, :]))
                f.write(f"Spatial bin_{j},{row}\n")
            f.write("\n")
    return


if __name__ == '__main__':
    main(course_grained=COURSE_GRAINED, CSV=CSV) 