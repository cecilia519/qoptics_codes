'''
Initial version created December 04, 2026
Cecilia Soroco (w ChatGPT)

Given two folders (with internal structure describes in docs for 'find_files' function), look for common npz files (matching first four digits from 0000-0500) and compare their contents. Output true if contents of folder are identical, false if different.
'''

import numpy as np
import npz_file_compare
from pathlib import Path
import os

################### EDIT HERE ################
## Enter both folder paths of the files you want to compare. They should have the same number of files in some subdirectory.
## Also indicate whether you want course_grained analysis (runs faster) or details about where differences occur (could take a while to run)

# FOLDER_PATH1 = 'G:/20261130_phiS_attempt/run_5_two_halves_npz_files'
# FOLDER_PATH2 = 'G:/20261130_phiS_attempt/run_37_npz_files'
# FOLDER_PATH2 = 'G:/20261130_phiS_attempt/run_5_npz_files'
FOLDER_PATH1 = 'mock_dir_nums'
FOLDER_PATH2 = 'mock_dir_nums_reordered'
COURSE_GRAINED = False
CSV = True
CSV_FOLDERNAME = 'test_folder'
CSV_FILENAME = 'test_csv'


###########################################################


'''
INPUT: Path to a directory
ASSUMES: Directory contains 1 subfolder which contains all the files. Each file is numbered in the first 4 characters (ie. 0001_file.npz and 0002_file.npz)
OUTPUT: The next file in the numerically sorted list of files. Every time the function is called, it iterates by one.
'''
def find_files(folder_path):
    # print('Cwd: ', os.getcwd())
    p = Path(folder_path)
    subdir = [x for x in p.iterdir() if x.is_dir()][0]
    files = [file for file in subdir.iterdir() if file.is_file() and file.suffix == '.npz']
    files.sort(key=lambda f: int(f.name[:4]))
    yield from files


'''
INPUTS: None
EFFECTS: Finds files in each folder path. Then iterates over files and compares them pairwise.
OUTPUTS: Prints True if all contents of the folders are identical
'''
def compare_folders():
    print(f'Comparing "{FOLDER_PATH1}" and "{FOLDER_PATH2}".')
    files1 =iter(find_files(FOLDER_PATH1))
    files2 = iter(find_files(FOLDER_PATH2))
    file1 = next(files1, None)
    file2 = next(files2, None)
    are_files_identical = []

    if CSV:
        Path(CSV_FOLDERNAME).mkdir(parents=True, exist_ok=True)

    while file1 is not None and file2 is not None:
        count1 = file1.name[:4]
        count2 = file2.name[:4]
        if int(count1) < int(count2):
            print(f"Missing {count1} in {FOLDER_PATH2}. Moving on to next")
            file1 = next(file1, None)
            continue
        if int(count1) > int(count2):
            print(f"Missing {count2} in {FOLDER_PATH1}. Moving on to next")
            file2 = next(file2, None)
            continue
        if count1 == count2:
            csv_name=False
            if CSV:
                csv_name = f'{CSV_FOLDERNAME}/{CSV_FILENAME}_{count1}'
            are_identical = npz_file_compare.main(file1, file2, course_grained=COURSE_GRAINED, csv=csv_name)
            are_files_identical.append(are_identical)
        file1 = next(files1, None)
        file2 = next(files2, None)

    if COURSE_GRAINED:
        all_identical = np.all(are_files_identical)
        print('Are folder contents identical?', all_identical)
    else:
        print(are_files_identical)
        

    return


'''
INPUT: Nested arrays of True/False corresponding to pairwise comparision of files in Folder1 and Folder2. Goes to the depth of comparing individual time bins
EFFECTS: Plots data.
'''
def plot_results(results):
    return -1

if __name__ == '__main__':
    compare_folders() 
