import numpy as np

### expected format (4, 100, 96 000) for (spatial_bins, atom_cycles, time_bins)

#### NPZ 1 ####
# Sample arrays

N_spatial_bins = 3
N_atom_cycles = 2
N_time_bins = 4

time_bin = np.arange(0, N_time_bins, 1)
atom_cycles = np.array([time_bin%2 for i in range(N_atom_cycles)])
spatial_bins = np.array([atom_cycles for i in range(N_spatial_bins)])

x = spatial_bins
print(x)

# Save to an uncompressed .npz file
np.savez('my_data1.npz', key=x)


#### NPZ 2 ####
# Sample arrays
time_bin = np.arange(0, N_time_bins, 1)
atom_cycles = np.array([(time_bin*0+1) for i in range(N_atom_cycles)])
spatial_bins = np.array([atom_cycles for i in range(N_spatial_bins-1)])
spatial_bins = np.concatenate([spatial_bins, 
                               np.array([[[1,0,1,0], [1,0,1,0]]], dtype=int)], axis=0)
# spatial_bins = np.concatenate([spatial_bins,
#                             np.array([[[0, 0, 0, 0], [1, 0, 1, 0]]], dtype=int)
# ], axis=0)

x = spatial_bins
x = spatial_bins
print(x)
# Save to an uncompressed .npz file
np.savez('my_data2.npz', key=x)
