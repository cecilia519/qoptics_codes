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

OUTPUT: if course_grained == True, returns T for identical and F for different
        else, returns list with more info about where the differences are
'''
def main(path1 = NPZ_PATH1, path2 = NPZ_PATH2, course_grained=True):
    try:

        if not path1.suffix == '.npz' or not path2.suffix == '.npz':
            print('Not a .npz file. Ignoring.')
            return
        file1 = np.load(path1)
        file2 = np.load(path2)
        are_identical = []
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
                # print('Are identical =', num_differences)
                are_identical.append(num_differences)
            else:
                n = np.shape(og_entry1)
                num_spatial_bins = n[0]
                differences_over_spatial_bins = []
                for i in range(num_spatial_bins):
                    entry1 = og_entry1[i]
                    entry2 = og_entry2[i]
                    if entry1.shape != entry2.shape:
                        print(f"Shape mismatch for key '{key}'")
                    elif np.array_equal(entry1, entry2, equal_nan=True):
                        lol = 'no differences!'
                        differences_over_spatial_bins.append(True)
                    else:
                        differences = compare_spatial_bins(i, entry1, entry2)
                        differences_over_spatial_bins.append(differences)
                        # print(f"spatial bin {i}")
                        # print("Number of differences:", int(differences[0]))
                        # print("Atom cycles with differences: ", differences[1])
                        # print("Location of differences: ", differences[2])
                are_identical.append(differences_over_spatial_bins)
    return are_identical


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
INPUT: two 2D np arrays
OUTPUT: array of true/false indicating whether corresponding elements are the same (true) or not (false)
'''
def compare_spatial_bins(i, entry1, entry2):
    # print(entry1, np.shape(entry1))
    # print(entry2, np.shape(entry2))
    atom_cycle = 0
    dictionary =  {}
    num_differences = show_differences(entry1, entry2, atom_cycle, dictionary)
    return num_differences
    


'''
INPUT: two np (nested) arrays and dictionary of form {atom cycle: [bins]} to keep track of which bins were different per atom cycle
EFFECT: Recursively goes through the nested arrays to count the number of differences in the data
OUTPUT: the number of differences in the data

ex./ e1 = [[0,0,0], [1,1,1]] and e2 = [[0,1,0], [1,0,1]]. Expected output is 2.
'''
def show_differences(entry1, entry2, atom_cycle, dictionary):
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

            result = show_differences(e1, e2, atom_cycle, dictionary)
            num_diff_time_bins += result[0]
            atom_cycle = result[1]
            dictionary = result[2]
        return num_diff_time_bins, atom_cycle, dictionary



if __name__ == '__main__':
    main() 
