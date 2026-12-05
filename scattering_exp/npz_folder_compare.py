'''
December 04, 2026
Cecilia Soroco

Given two folders (with internal structure describes in docs for 'find_files' function), look for common npz files (matching first four digits from 0000-0500) and compare their contents. Output true if contents of folder are identical, false if different.
'''

import numpy as np
import npz_file_compare
from pathlib import Path


################### EDIT HERE ################
## Enter both folder paths of the files you want to compare. They should have the same number of files in some subdirectory.
## Also indicate whether you want course_grained analysis (runs faster) or details about where differences occur (could take a while to run)

FOLDER_PATH1 = 'qoptics_codes/scattering_exp/mock_dir'
FOLDER_PATH2 = 'qoptics_codes/scattering_exp/mock_dir'
COURSE_GRAINED = True

###########################################################


'''
INPUT: Path to a directory
ASSUMES: Directory contains 1 subfolder which contains all the files
OUTPUT: Python generator which can be iterated over to go through all the files
'''
def find_files(folder_path):
    p = Path(folder_path)
    subdir = [x for x in p.iterdir() if x.is_dir()][0]
    files_iterator = (file for file in subdir.iterdir() if file.is_file())
    return files_iterator



def main():
    files1 = find_files(FOLDER_PATH1)
    files2 = find_files(FOLDER_PATH2)

    are_files_identical = []
    for file1 in files1:
        file2 = next(files2)

        file_name1 = file1.name
        count1 = file_name1.split('_', 1)[0]
        file_name2 = file2.name
        count2 = file_name2.split('_', 1)[0]

        if count1 == count2:
            are_identical = npz_file_compare.main(file1, file2, course_grained=COURSE_GRAINED)
            are_files_identical.append(are_identical)

    all_identical = np.all(are_files_identical)
    print('Are folder contents identical?', all_identical)
    return

if __name__ == '__main__':
    main() 
