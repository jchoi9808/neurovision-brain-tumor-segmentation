
import streamlit as st
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from visualization_3d import create_3d_figure

# Page configuration
st.set_page_config(
    page_title="Brain Tumor AI",
    page_icon="🧠",
    layout="wide"
)

# Sidebar
st.sidebar.title("About This Project")
st.sidebar.markdown(
    """
    **Brain Tumor AI**

    A local MRI segmentation and visualization prototype.

    **Features**
    - 4 MRI modalities
    - 3D tumor segmentation
    - Multiplanar MRI viewer
    - Interactive 3D reconstruction

    **Model**
    - Pretrained 3D Attention U-Net
    - BraTS tumor labels
    - CPU-based inference
    """
)

st.sidebar.divider()
st.sidebar.caption(
    "Developed as an educational research project. "
    "Not intended for clinical use."
)

st.title("Brain Tumor Segmentation & Visualization")
st.caption(
    "An interactive research prototype for 3D MRI analysis "
    "and tumor-region visualization."
)

# File paths
MRI_PATH = "../data/raw/Task01_BrainTumour/imagesTr/BRATS_457.nii.gz"
SEG_PATH = "results/BRATS_457_segmentation.nii.gz"

@st.cache_data
def load_data():
    mri = nib.load(MRI_PATH).get_fdata()
    seg = nib.load(SEG_PATH).get_fdata()

    return mri, seg

mri, seg = load_data()

# Scan overview
info1, info2, info3 = st.columns(3)

with info1:
    st.metric("MRI Scan", "BRATS_457")

with info2:
    st.metric("MRI Dimensions", "240 × 240 × 155")

with info3:
    st.metric("Imaging Modalities", "4")

# Segmentation summary
st.subheader("Segmentation Overview")

# Individual segmentation labels
tumor1, tumor2, tumor3 = st.columns(3)

with tumor1:
    st.metric(
        "Non-enhancing Core",
        f"{np.count_nonzero(seg == 1):,} voxels"
    )

with tumor2:
    st.metric(
        "Edema",
        f"{np.count_nonzero(seg == 2):,} voxels"
    )

with tumor3:
    st.metric(
        "Enhancing Tumor",
        f"{np.count_nonzero(seg == 4):,} voxels"
    )

# Combined BraTS regions
st.markdown("**Combined Tumor Regions**")

region1, region2 = st.columns(2)

with region1:
    st.metric(
        "Tumor Core (TC)",
        f"{np.count_nonzero((seg == 1) | (seg == 4)):,} voxels"
    )

with region2:
    st.metric(
        "Whole Tumor (WT)",
        f"{np.count_nonzero(seg > 0):,} voxels"
    )


st.header("Multiplanar MRI Viewer")
st.caption(
    "Explore axial, coronal, and sagittal MRI slices "
    "with predicted tumor-region overlays."
)

st.info(
    "Research prototype only. Predictions are not clinically "
    "validated and must not be used for medical diagnosis."
)

# Select MRI modality
modality = st.selectbox(
    
    "MRI Modality",
    ["FLAIR", "T1", "T1gd", "T2"]
)

modality_index = ["FLAIR", "T1", "T1gd", "T2"].index(modality)

volume = mri[:, :, :, modality_index]

# Slice selectors
x, y, z = volume.shape

col1, col2, col3 = st.columns(3)

with col1:
    axial_idx = st.slider("Axial slice", 0, z - 1, z // 2)

with col2:
    coronal_idx = st.slider("Coronal slice", 0, y - 1, y // 2)

with col3:
    sagittal_idx = st.slider("Sagittal slice", 0, x - 1, x // 2)

# Consistent tumor-region colors
tumor_cmap = ListedColormap([
    (0, 0, 0, 0),  # Background
    "#F59E0B",     # Label 1: Tumor Core
    "#38BDF8",     # Label 2: Edema
    (0, 0, 0, 0),  # Unused label 3
    "#EF4444"      # Label 4: Enhancing Tumor
])

tumor_norm = BoundaryNorm(
    np.arange(-0.5, 5.5, 1),
    tumor_cmap.N
)

# Display slices
fig, axes = plt.subplots(1, 3, figsize=(16, 6))

slices = [
    (volume[:, :, axial_idx], seg[:, :, axial_idx], "Axial"),
    (volume[:, coronal_idx, :], seg[:, coronal_idx, :], "Coronal"),
    (volume[sagittal_idx, :, :], seg[sagittal_idx, :, :], "Sagittal")
]

for ax, (image, mask, title) in zip(axes, slices):
    ax.imshow(np.rot90(image), cmap="gray")
    rotated_mask = np.rot90(mask)
    overlay = np.ma.masked_where(rotated_mask == 0, rotated_mask)
    ax.imshow(
        overlay,
        cmap=tumor_cmap,
        norm=tumor_norm,
        alpha=0.55
    )
    ax.set_title(title)
    ax.axis("off")

st.pyplot(fig)
plt.close(fig)

# Tumor region legend
legend_col1, legend_col2, legend_col3 = st.columns(3)

with legend_col1:
    st.markdown("🔵 **Edema**")

with legend_col2:
    st.markdown("🟠 **Tumor Core**")

with legend_col3:
    st.markdown("🔴 **Enhancing Tumor**")

# 3D Tumor Visualization
st.markdown("---")

st.header("Interactive 3D Tumor Reconstruction")
st.caption(
    "Explore the reconstructed MRI-derived surface and predicted "
    "tumor subregions. Rotate, zoom, and inspect the 3D rendering."
)

@st.cache_resource
def load_3d_model():
    return create_3d_figure()

fig_3d = load_3d_model()

st.plotly_chart(
    fig_3d,
    use_container_width=True
)