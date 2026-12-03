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
EFFECT: goes through each key in the npz files and compares their values. If the files are identical, they will have the same keys (no more and no less), and each key will have the same value.
OUTPUT: a list of the keys with different values. It will print the number of those keys.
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


    difference_counter = 0
    difference_list = []
    for key in sorted(keys1 & keys2):
        entry1 = file1[key]
        entry2 = file2[key]

        if entry1.shape != entry2.shape:
            print(f"Shape mismatch for key{key}")
        elif np.array_equal(entry1, entry2, equal_nan=True):
            lol = 'great'
            pass
        else:
            difference_counter += 1
            difference_list.append(key)

    print(f"Number of shared keys with different values: {difference_counter}")
    print(difference_list)

    return difference_list



if __name__ == '__main__':
    diff_list = main() 
