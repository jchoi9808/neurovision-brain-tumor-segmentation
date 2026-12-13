import nibabel as nib
import numpy as np

path = "../data/raw/Task01_BrainTumour/imagesTr/BRATS_457.nii.gz"
mri = nib.load(path).get_fdata(dtype=np.float32)

t1 = mri[..., 1]

print("T1 minimum:", t1.min())
print("T1 maximum:", t1.max())

nonzero = t1[t1 > 0]

print("T1 percentiles:")
print(np.percentile(nonzero, [1, 2, 5, 10, 15, 20]))

# Check whether all modalities share the same foreground mask
for i, name in enumerate(["FLAIR", "T1", "T1gd", "T2"]):
    print(name, np.count_nonzero(mri[..., i]))

print(
    "All foreground masks identical:",
    np.array_equal(mri[..., 0] > 0, mri[..., 1] > 0)
    and np.array_equal(mri[..., 0] > 0, mri[..., 2] > 0)
    and np.array_equal(mri[..., 0] > 0, mri[..., 3] > 0)
)