'''
A script to compare two .npz files for similarity. 
Edit the file1 and file2 variable paths in main()

Adapted from ChatGPT by Cecilia Soroco
Dec 03 2026
'''

import numpy as np

######### EDIT HERE ONLY ############
## The first path is assigned to 'file1' and the second path is assigned to 'file2'
NPZ_PATH1 = 'my_data1.npz'
NPZ_PATH2 = 'my_data2.npz'
#####################################



'''
INPUT: Nothing, but you should edit the file paths to each .npz file defined above. 
ASSUMES: assumes there is only one 'key' (it should be something like 'time_binning'). Also assumes all the data is binary.
EFFECT: goes through each key in the npz files and compares their values. 
If the files are identical, they will have the same keys (no more and no less), and each key will have the same value.

OUTPUT: The number of differences in the npz files.
'''
def main():
    
    file1 = np.load(NPZ_PATH1)
    file2 = np.load(NPZ_PATH2)

    keys1 = set(file1.files)
    keys2 = set(file2.files)

    Keys_only_in_file1 = keys1 - keys2
    Keys_only_in_file2 = keys2 - keys1

    if Keys_only_in_file1:
        print(f"Keys only contained in file '{NPZ_PATH1}': {Keys_only_in_file1}")
    if Keys_only_in_file2:
        print(f"Keys only contained in file '{NPZ_PATH2}': {Keys_only_in_file2}")


    display_counter = 0
    keys = sorted(keys1 & keys2)  # actually there is probably only 1
    # print(keys)
    for key in keys:
        entry1 = file1[key]
        entry2 = file2[key]

        if entry1.shape != entry2.shape:
            print(f"Shape mismatch for key '{key}'")
        elif np.array_equal(entry1, entry2, equal_nan=True):
            lol = 'great'
            pass
        else:
            num_differences = quantify_difference(entry1, entry2)
            print("Number of differences:", num_differences)
            
        display_counter+=1
    return num_differences


'''
INPUT: two np (nested) arrays
EFFECT: Recursively goes through the nested arrays to count the number of differences in the data
OUTPUT: the number of differences in the data

ex./ e1 = [[0,0,0], [1,1,1]] and e2 = [[0,1,0], [1,0,1]]. Expected output is 2.
'''
def quantify_difference(entry1, entry2):
    if not isinstance(entry1[0], np.ndarray):
        areEqual = np.array_equal(entry1, entry2)
        count_differences = np.logical_xor(entry1, entry2)
        return sum(count_differences)

    else:
        s = np.shape(entry1)
        assert s[0] == np.shape(entry2)[0]

        num_diff_time_bins = 0
        for i in range(s[0]):
            e1 = entry1[i]
            e2 = entry2[i]

            num_diff_time_bins += quantify_difference(e1, e2)
        return num_diff_time_bins

if __name__ == '__main__':
    num_differences = main() 
