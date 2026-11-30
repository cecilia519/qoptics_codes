#!/bin/sh

#### A script to process the output data from the TPX3 camera.
############
#### Vida-Michelle Nixon
#### 27 March 2026
############
#### v1 - initial draft of the script

#working_dir="/data/LMI/20260505/testing_first_hit_arrival_time_wrt_TDC_pulse_2"
#fine_dir="2026_mei_05_14h01m35s"

dir="/data/LMI/20261105_focussed_repump/initial_imaging/20261120_secondary_scattering/signal_and_FR2p0_13h12m48s"
# timewalk_file="/data/LMI/20260707/phiS_attempt/run_203_00h08m11s/processed_full_200ns_timewalk.h5" #optional
#dir=$working_dir/$fine_dir
echo $dir

# Entire directory, full processing
# /home/asi/Luna/bin/tpx3dump process -i $dir/raw -o $dir/processed_full_200ns.h5 --eps-t 200ns --eps-s 1 --tof-tdc-reference TDC1Rising --time-bin-interval 100ms --num-time-bins 1 --discard-pixel-data

#including timewalk statistics (make them from the file)
/home/asi/Luna/bin/tpx3dump process -i $dir/raw -o $dir/processed_full_200ns_timewalk.h5 --eps-t 200ns --eps-s 1 --tof-tdc-reference TDC1Rising --time-bin-interval 100ms --num-time-bins 1 #--calculate-timewalk-statistics #--discard-pixel-data

#use timewalk correction from another file
# /home/asi/Luna/bin/tpx3dump process -i $dir/raw -o $dir/processed_full_200ns_timewalk_corrected.h5 --eps-t 200ns --eps-s 1 --tof-tdc-reference TDC1Rising --time-bin-interval 100ms --num-time-bins 1 --timewalk-file $timewalk_file --ctot-cut 450 --discard-pixel-data

#apply timewalk correction
#/home/asi/Luna/bin/tpx3dump apply-timewalk-correction --timewalk-file $dir/processed_full_200ns_timewalk.h5 --output-file $dir/processed_full_200ns_timewalk_corrected.h5 --ctot-cut 450

#----------------------------------------------------------
# Use if you want to generate a yaml file
# ./tpx3dump dry-run   

# Use --raw-only as an argument if you don't want any clustering/post-processing
# --tof-tdc-reference TDC1Rising
# --disable-clustering
# binning for Luna PROCESSING, not data binning!: --time-bin-interval 1ms --num-time-bins 5

# Time binning:changing processing parameters to collect data in specified time bins
#tpx3dump process -i ./filepath/.tpx3 -o ./filepath/output.h5 --time-bin-interval 10ns

# Single file, full processing
# /home/asi/Luna/bin/tpx3dump process -i $dir/raw/fL2R_000041.tpx3 -o $dir/processed_full_1_file.hdf5 --eps-t 100ns --eps-s 1 --tof-tdc-reference TDC1Rising --time-bin-interval 100ms --num-time-bins 1

