'''
A script to compare two .npz files for similarity. 
Edit the file1 and file2 variable paths in main()

Adapted from ChatGPT by Cecilia Soroco
Dec 03 2026
'''

import numpy as np

######### EDIT HERE ONLY ############
## The first path is assigned to 'file1' and the second path is assigned to 'file2'
NPZ_PATH1 = 'my_data1_v1.npz'
NPZ_PATH2 = 'my_data2_v1.npz'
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
        og_entry1 = file1[key]
        og_entry2 = file2[key]

        n = np.shape(og_entry1)
        num_spatial_bins = n[0]

        for i in range(num_spatial_bins):
            entry1 = og_entry1[i]
            entry2 = og_entry2[i]
            print(entry1, np.shape(entry1))
            print(entry2, np.shape(entry2))

            if entry1.shape != entry2.shape:
                print(f"Shape mismatch for key '{key}'")
            elif np.array_equal(entry1, entry2, equal_nan=True):
                lol = 'great'
                pass
            else:
                atom_cycle = 0
                dictionary =  {}
                num_differences = quantify_difference(entry1, entry2, atom_cycle, dictionary)
                print(f"spatial bin {i}")
                print("Number of differences:", int(num_differences[0]))
                print("Atom cycles with differences: ", num_differences[1])
                print("Location of differences: ", num_differences[2])

    return 


'''
INPUT: two np (nested) arrays and dictionary of form {atom cycle: [bins]} to keep track of which bins were different per atom cycle
EFFECT: Recursively goes through the nested arrays to count the number of differences in the data
OUTPUT: the number of differences in the data

ex./ e1 = [[0,0,0], [1,1,1]] and e2 = [[0,1,0], [1,0,1]]. Expected output is 2.
'''
def quantify_difference(entry1, entry2, atom_cycle, dictionary):
    if not isinstance(entry1[0], np.ndarray):
        areEqual = np.array_equal(entry1, entry2)
        count_differences = np.logical_xor(entry1, entry2)

        if not areEqual:
            diff_bins = dictionary[atom_cycle]
            # print(diff_bins)
            if diff_bins == []:
                diff_bins = [0]
            else:
                diff_bins =  diff_bins + [diff_bins[-1]+1]
            dictionary[atom_cycle] = count_differences

        return sum(count_differences), atom_cycle, dictionary

    else:
        s = np.shape(entry1)
        assert s[0] == np.shape(entry2)[0]
        num_diff_time_bins = 0
        for i in range(s[0]):
            e1 = entry1[i]
            e2 = entry2[i]
            if isinstance(e1, np.ndarray):
                atom_cycle += 1
                dictionary[atom_cycle] = []

            result = quantify_difference(e1, e2, atom_cycle, dictionary)
            num_diff_time_bins += result[0]
            atom_cycle = result[1]
            dictionary = result[2]
        return num_diff_time_bins, atom_cycle, dictionary

if __name__ == '__main__':
    main() 
