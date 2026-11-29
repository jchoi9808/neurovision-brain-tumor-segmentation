import nibabel as nib
import numpy as np

path = "results/BRATS_457_segmentation.nii.gz"

seg = nib.load(path)
data = seg.get_fdata()

print("Shape:", data.shape)
print("Data type:", data.dtype)
print("Unique labels:", np.unique(data))
print("Voxel counts:")

for label in np.unique(data):
    print(f"  Label {int(label)}: {np.sum(data == label)}")