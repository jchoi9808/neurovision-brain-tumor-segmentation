
from pathlib import Path

import streamlit as st
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from matplotlib.colors import ListedColormap, BoundaryNorm
from visualization_3d import create_3d_figure


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NeuroVision | Brain MRI Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. FILE PATHS
# ==================================================

APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent
PROJECT_ROOT = REPO_DIR.parent

MRI_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "Task01_BrainTumour" / "imagesTr"
    / "BRATS_457.nii.gz"
)

SEG_PATH = (
    REPO_DIR / "results"
    / "BRATS_457_segmentation.nii.gz"
)

OPENMAP_DIR = (
    PROJECT_ROOT / "OpenMAP-T1"
)

ANATOMY_PATH = (
    OPENMAP_DIR / "data" / "output"
    / "BRATS_457_T1" / "parcellated"
    / "BRATS_457_T1_Type1_Level3.nii.gz"
)

LOOKUP_DIR = (
    OPENMAP_DIR / "level" / "OpenMAP-T1"
)

REGION_NAMES_PATH = (
    LOOKUP_DIR / "Level_ROI_Name.csv"
)

REGION_NUMBERS_PATH = (
    LOOKUP_DIR / "Level_ROI_No.csv"
)


# ==================================================
# 3. APPLICATION STYLING
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}

[data-testid="stHeader"] {
    background-color: #0B1120;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

h1, h2, h3 {
    color: #F1F5F9;
}

p, label {
    color: #CBD5E1;
}

[data-testid="stMetric"] {
    background-color: #172235;
    border: 1px solid #263449;
    padding: 16px;
    border-radius: 10px;
}

[data-testid="stMetricValue"] {
    color: #5EEAD4;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

div[data-baseweb="select"] {
    background-color: #172235;
}

.stSlider {
    padding-top: 6px;
}

hr {
    border-color: #263449;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #111C2E;
    border-color: #263449;
    border-radius: 12px;
}

.section-label {
    color: #5EEAD4;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.main-title {
    color: #F8FAFC;
    font-size: 36px;
    font-weight: 750;
    letter-spacing: -1px;
    margin-bottom: 4px;
}

.subtitle {
    color: #94A3B8;
    font-size: 15px;
    margin-bottom: 20px;
}

.info-text {
    color: #94A3B8;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        "<div class='section-label'>PROJECT INFORMATION</div>",
        unsafe_allow_html=True
    )

    st.title("🧠 NeuroVision")

    st.markdown(
        "An interactive brain MRI segmentation "
        "and anatomical visualization platform."
    )

    st.divider()

    st.markdown("**PLATFORM FEATURES**")

    st.markdown("""
    - Multimodal MRI exploration
    - Automated tumor segmentation
    - OpenMAP-T1 anatomical parcellation
    - Interactive 3D reconstruction
    - Tumor-region analysis
    """)

    st.divider()

    st.markdown("**MODEL INFORMATION**")

    st.markdown("""
    - Pretrained 3D Attention U-Net
    - Four MRI input modalities
    - BraTS tumor segmentation labels
    - Precomputed local prediction
    """)

    st.divider()

    st.caption(
        "Educational research prototype. "
        "Not clinically validated and not intended "
        "for medical diagnosis."
    )



# ==================================================
# 5. HEADER
# ==================================================

st.caption("NEUROIMAGING  •  AI RESEARCH PLATFORM")

st.title("NeuroVision")

st.markdown(
    "Brain MRI Segmentation & Anatomical 3D Visualization"
)

st.divider()

# ==================================================
# 6. LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    mri = nib.load(str(MRI_PATH)).get_fdata()
    seg = nib.load(str(SEG_PATH)).get_fdata()

    return mri, seg


@st.cache_data
def load_anatomy():

    return np.asarray(
        nib.load(str(ANATOMY_PATH)).dataobj
    )


@st.cache_data
def load_region_mapping():

    names = pd.read_csv(REGION_NAMES_PATH)
    numbers = pd.read_csv(REGION_NUMBERS_PATH)

    mapping = pd.DataFrame({
        "Type1_Level3": numbers["Type1_Level3"],
        "Anatomical_Name": names["Type1_Level5"]
    })

    mapping = (
        mapping
        .dropna()
        .drop_duplicates(subset="Type1_Level3")
        .sort_values("Type1_Level3")
    )

    return mapping


# Verify required files

required_files = [
    MRI_PATH,
    SEG_PATH,
    ANATOMY_PATH,
    REGION_NAMES_PATH,
    REGION_NUMBERS_PATH
]

missing_files = [
    str(path) for path in required_files
    if not path.exists()
]

if missing_files:

    st.error("Required project files are missing:")

    for path in missing_files:
        st.write(path)

    st.stop()


with st.spinner("Loading MRI and segmentation data..."):

    mri, seg = load_data()
    anatomy = load_anatomy()
    region_mapping = load_region_mapping()


if mri.shape[:3] != seg.shape:
    st.error("MRI and tumor segmentation dimensions do not match.")
    st.stop()

if anatomy.shape != seg.shape:
    st.error(
        "Anatomical parcellation and tumor segmentation "
        "dimensions do not match."
    )
    st.stop()


# ==================================================
# 7. STUDY OVERVIEW
# ==================================================

st.markdown(
    "<div class='section-label'>STUDY OVERVIEW</div>",
    unsafe_allow_html=True
)

overview1, overview2 = st.columns(2)

with overview1:
    st.metric("MRI Study", "BRATS_457")

with overview2:
    st.metric("Volume Dimensions", "240 × 240 × 155")

overview3, overview4 = st.columns(2)

with overview3:
    st.metric("MRI Modalities", "4")

with overview4:
    st.metric(
        "Tumor Voxels",
        f"{np.count_nonzero(seg > 0):,}"
    )

# ==================================================
# 8. SEGMENTATION ANALYSIS
# ==================================================

st.markdown("---")

st.markdown(
    "<div class='section-label'>SEGMENTATION ANALYSIS</div>",
    unsafe_allow_html=True
)

st.subheader("Tumor Region Overview")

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


tc, wt = st.columns(2)

with tc:
    st.metric(
        "Tumor Core (TC)",
        f"{np.count_nonzero((seg == 1) | (seg == 4)):,} voxels"
    )

with wt:
    st.metric(
        "Whole Tumor (WT)",
        f"{np.count_nonzero(seg > 0):,} voxels"
    )


# ==================================================
# 9. ANATOMICAL REGION EXPLORER
# ==================================================

st.markdown("---")

st.markdown(
    "<div class='section-label'>ANATOMICAL EXPLORATION</div>",
    unsafe_allow_html=True
)

st.subheader("OpenMAP-T1 Region Explorer")

st.caption(
    "Select an anatomical structure to highlight it "
    "in the multiplanar MRI viewer and 3D reconstruction."
)

region_options = region_mapping["Type1_Level3"].tolist()

selected_region = st.selectbox(
    "Anatomical Structure",
    region_options,
    format_func=lambda x: str(
        region_mapping.loc[
            region_mapping["Type1_Level3"] == x,
            "Anatomical_Name"
        ].iloc[0]
    )
)

selected_name = region_mapping.loc[
    region_mapping["Type1_Level3"] == selected_region,
    "Anatomical_Name"
].iloc[0]

st.markdown(
    f"""
    <div style="
        background:#13283A;
        border:1px solid #245064;
        border-radius:9px;
        padding:12px 16px;
        margin:8px 0 18px 0;
    ">
        <div style="color:#5EEAD4;font-size:11px;
                    font-weight:700;letter-spacing:1px;">
            SELECTED ANATOMICAL STRUCTURE
        </div>
        <div style="color:#F1F5F9;font-size:18px;
                    font-weight:600;margin-top:4px;">
            {selected_name}
        </div>
        <div style="color:#94A3B8;font-size:12px;margin-top:3px;">
            OpenMAP-T1 · Type1 Level 3 · Label {selected_region}
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 10. MRI EXPLORER
# ==================================================

st.markdown("---")

st.markdown(
    "<div class='section-label'>MULTIPLANAR IMAGING</div>",
    unsafe_allow_html=True
)

st.subheader("MRI Explorer")

st.caption(
    "Explore axial, coronal, and sagittal MRI slices "
    "with predicted tumor overlays and anatomical highlighting."
)

modality = st.selectbox(
    "MRI Sequence",
    ["FLAIR", "T1", "T1gd", "T2"]
)

modality_index = [
    "FLAIR", "T1", "T1gd", "T2"
].index(modality)

volume = mri[:, :, :, modality_index]

x, y, z = volume.shape


# Slice controls

st.markdown("**SLICE POSITION**")

col1, col2, col3 = st.columns(3)

with col1:
    axial_idx = st.slider(
        "Axial",
        0, z - 1,
        z // 2
    )

with col2:
    coronal_idx = st.slider(
        "Coronal",
        0, y - 1,
        y // 2
    )

with col3:
    sagittal_idx = st.slider(
        "Sagittal",
        0, x - 1,
        x // 2
    )


# ==================================================
# 11. TUMOR COLOR MAPPING
# ==================================================

tumor_cmap = ListedColormap([
    (0, 0, 0, 0),
    "#F59E0B",
    "#38BDF8",
    (0, 0, 0, 0),
    "#EF4444"
])

tumor_norm = BoundaryNorm(
    np.arange(-0.5, 5.5, 1),
    tumor_cmap.N
)


# ==================================================
# 12. MULTIPLANAR IMAGE DISPLAY
# ==================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 6),
    facecolor="#0B1120"
)

slices = [
    (
        volume[:, :, axial_idx],
        seg[:, :, axial_idx],
        anatomy[:, :, axial_idx],
        f"AXIAL · Slice {axial_idx}"
    ),
    (
        volume[:, coronal_idx, :],
        seg[:, coronal_idx, :],
        anatomy[:, coronal_idx, :],
        f"CORONAL · Slice {coronal_idx}"
    ),
    (
        volume[sagittal_idx, :, :],
        seg[sagittal_idx, :, :],
        anatomy[sagittal_idx, :, :],
        f"SAGITTAL · Slice {sagittal_idx}"
    )
]


for ax, (image, mask, anatomical_slice, title) in zip(
    axes, slices
):

    ax.set_facecolor("#0B1120")

    ax.imshow(
        np.rot90(image),
        cmap="gray",
        interpolation="bilinear"
    )

    rotated_mask = np.rot90(mask)

    overlay = np.ma.masked_where(
        rotated_mask == 0,
        rotated_mask
    )

    ax.imshow(
        overlay,
        cmap=tumor_cmap,
        norm=tumor_norm,
        alpha=0.55
    )

    selected_mask = np.rot90(
        anatomical_slice == selected_region
    )

    if np.any(selected_mask):

        ax.contour(
            selected_mask.astype(float),
            levels=[0.5],
            colors=["#2DD4BF"],
            linewidths=1.2
        )

    ax.set_title(
        title,
        color="#E2E8F0",
        fontsize=11,
        fontweight="bold",
        pad=12
    )

    ax.axis("off")


fig.tight_layout(pad=2.0)

st.pyplot(
    fig,
    use_container_width=True
)

plt.close(fig)



# ==================================================
# 13. SEGMENTATION LEGEND
# ==================================================

st.markdown("**SEGMENTATION LEGEND**")

legend_col1, legend_col2 = st.columns(2)

with legend_col1:
    st.markdown("🟦 Edema")
    st.markdown("🟧 Non-enhancing Core")

with legend_col2:
    st.markdown("🟥 Enhancing Tumor")
    st.markdown("🟩 Selected Anatomy")

# ==================================================
# 14. 3D RECONSTRUCTION
# ==================================================

st.markdown("---")

st.markdown(
    "<div class='section-label'>THREE-DIMENSIONAL VISUALIZATION</div>",
    unsafe_allow_html=True
)

st.subheader("3D Brain Tumor Reconstruction")

st.caption(
    "Interactive anatomical and tumor-region visualization. "
    "Rotate, zoom, and inspect the spatial relationships "
    "between the selected anatomical structure and tumor regions."
)


@st.cache_resource
def load_3d_model(selected_region):

    return create_3d_figure(selected_region)


with st.spinner("Generating 3D reconstruction..."):

    fig_3d = load_3d_model(selected_region)


st.plotly_chart(
    fig_3d,
    use_container_width=True,
    config={
        "displayModeBar": True,
        "scrollZoom": True,
        "displaylogo": False
    }
)


# ==================================================
# 15. FOOTER
# ==================================================

st.divider()

st.markdown(
    "<center>NEUROVISION</center>",
    unsafe_allow_html=True
)

st.caption(
    "Brain MRI Segmentation & 3D Visualization Research Prototype"
)

st.caption(
    "Not clinically validated · Not intended for medical diagnosis"
)
