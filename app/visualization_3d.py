
from pathlib import Path

import nibabel as nib
import numpy as np
import plotly.graph_objects as go

from scipy.ndimage import (
    gaussian_filter,
    binary_closing,
    binary_fill_holes,
)
from skimage import measure


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent
PROJECT_ROOT = REPO_DIR.parent

SEG_PATH = (
    REPO_DIR / "results" / "BRATS_457_segmentation.nii.gz"
)

MRI_PATH = (
    PROJECT_ROOT / "data" / "raw" /
    "Task01_BrainTumour" / "imagesTr" / "BRATS_457.nii.gz"
)

ANATOMY_PATH = (
    PROJECT_ROOT / "OpenMAP-T1" / "data" / "output"
    / "BRATS_457_T1" / "parcellated"
    / "BRATS_457_T1_Type1_Level3.nii.gz"
)


# --------------------------------------------------
# VISUALIZATION SETTINGS
# --------------------------------------------------

ANATOMY_SIGMA = 2.4
SELECTED_REGION_SIGMA = 1.2
TUMOR_SIGMA = 0.8

ANATOMY_STEP_SIZE = 2
SELECTED_REGION_STEP_SIZE = 2
TUMOR_STEP_SIZE = 1


# --------------------------------------------------
# SURFACE GENERATION
# --------------------------------------------------

def create_surface(volume, sigma, step_size):

    smoothed = gaussian_filter(
        volume.astype(np.float32),
        sigma=sigma
    )

    vertices, faces, _, _ = measure.marching_cubes(
        smoothed,
        level=0.5,
        step_size=step_size,
        allow_degenerate=False
    )

    return vertices, faces


def clean_segmentation(seg, min_component_size=200):

    cleaned = np.zeros_like(seg)

    for label in [1, 2, 4]:

        mask = seg == label

        components = measure.label(
            mask,
            connectivity=3
        )

        sizes = np.bincount(components.ravel())

        keep = sizes >= min_component_size
        keep[0] = False

        cleaned[keep[components]] = label

    return cleaned


def largest_component(mask):

    components = measure.label(
        mask,
        connectivity=3
    )

    sizes = np.bincount(components.ravel())

    if len(sizes) <= 1:
        return mask

    largest = np.argmax(sizes[1:]) + 1

    return components == largest


def create_anatomical_mask(anatomy):

    mask = anatomy > 0

    mask = binary_closing(
        mask,
        iterations=3
    )

    mask = binary_fill_holes(mask)

    mask = largest_component(mask)

    return mask


# --------------------------------------------------
# MAIN 3D FIGURE
# --------------------------------------------------

def create_3d_figure(selected_region=None):

    # Load data
    seg_img = nib.load(str(SEG_PATH))
    anatomy_img = nib.load(str(ANATOMY_PATH))
    mri_img = nib.load(str(MRI_PATH))

    seg = np.asarray(seg_img.dataobj)
    anatomy = np.asarray(anatomy_img.dataobj)
    mri = np.asarray(mri_img.dataobj)

    seg = clean_segmentation(seg)

    if mri.shape[:3] != seg.shape:
        raise ValueError(
            "MRI and tumor segmentation shapes do not match."
        )

    if not np.allclose(mri_img.affine, seg_img.affine):
        raise ValueError(
            "MRI and tumor segmentation affines do not match."
        )

    # Verify alignment
    if seg.shape != anatomy.shape:
        raise ValueError(
            f"Shape mismatch: tumor {seg.shape}, "
            f"anatomy {anatomy.shape}"
        )

    if not np.allclose(
        seg_img.affine,
        anatomy_img.affine
    ):
        raise ValueError(
            "Tumor segmentation and anatomical parcellation "
            "do not share the same affine."
        )

    fig = go.Figure()

    # --------------------------------------------------
    # 1. OUTER ANATOMICAL BRAIN SURFACE
    # --------------------------------------------------

    brain_mask = np.any(mri != 0, axis=-1)

    brain_mask = binary_closing(
        brain_mask,
        iterations=2
    )

    brain_mask = binary_fill_holes(brain_mask)
    brain_mask = largest_component(brain_mask)

    anatomy_vertices, anatomy_faces = create_surface(
        brain_mask,
        sigma=2.0,
        step_size=2
    )

    fig.add_trace(go.Mesh3d(
        x=anatomy_vertices[:, 0],
        y=anatomy_vertices[:, 1],
        z=anatomy_vertices[:, 2],
        i=anatomy_faces[:, 0],
        j=anatomy_faces[:, 1],
        k=anatomy_faces[:, 2],

        color="#A8B8CC",
        opacity=0.20,
        name="Anatomical Brain",
        showlegend=False,
        hoverinfo="skip",

        flatshading=False,

        lighting=dict(
            ambient=0.6,
            diffuse=0.85,
            specular=0.25,
            roughness=0.7,
            fresnel=0.1
        ),

        lightposition=dict(
            x=100,
            y=200,
            z=150
        )
    ))

    # --------------------------------------------------
    # 2. SELECTED ANATOMICAL REGION
    # --------------------------------------------------

    if selected_region is not None:

        selected_anatomy_mask = (
            anatomy == selected_region
        )

        if np.any(selected_anatomy_mask):

            region_vertices, region_faces = create_surface(
                selected_anatomy_mask,
                sigma=SELECTED_REGION_SIGMA,
                step_size=SELECTED_REGION_STEP_SIZE
            )

            fig.add_trace(go.Mesh3d(
                x=region_vertices[:, 0],
                y=region_vertices[:, 1],
                z=region_vertices[:, 2],
                i=region_faces[:, 0],
                j=region_faces[:, 1],
                k=region_faces[:, 2],

                color="#2DD4BF",
                opacity=0.25,
                name="Selected Anatomical Region",
                showlegend=True,
                hovertemplate=(
                    "Selected Anatomical Region"
                    "<extra></extra>"
                ),

                flatshading=False,

                lighting=dict(
                    ambient=0.65,
                    diffuse=0.9,
                    specular=0.3,
                    roughness=0.6
                )
            ))

    # --------------------------------------------------
    # 3. TUMOR REGIONS
    # --------------------------------------------------

    regions = {
        "Edema": {
            "label": 2,
            "color": "#38BDF8"
        },
        "Non-enhancing Core": {
            "label": 1,
            "color": "#F59E0B"
        },
        "Enhancing Tumor": {
            "label": 4,
            "color": "#EF4444"
        }
    }

    for name, settings in regions.items():

        tumor_mask = seg == settings["label"]

        if not np.any(tumor_mask):
            continue

        vertices, faces = create_surface(
            tumor_mask,
            sigma=TUMOR_SIGMA,
            step_size=TUMOR_STEP_SIZE
        )

        fig.add_trace(go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],

            color=settings["color"],
            opacity=1.0,
            name=name,

            hovertemplate=(
                name + "<extra></extra>"
            ),

            flatshading=False,

            lighting=dict(
                ambient=0.65,
                diffuse=0.9,
                specular=0.35,
                roughness=0.55
            )
        ))

    # --------------------------------------------------
    # 4. FIGURE LAYOUT
    # --------------------------------------------------

    fig.update_layout(

        title=dict(
            text="3D Brain Tumor Reconstruction",
            x=0.5,
            font=dict(
                size=22,
                color="#E2E8F0"
            )
        ),

        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),

            aspectmode="data",
            bgcolor="#0B1120",

            camera=dict(
                eye=dict(
                    x=1.35,
                    y=1.35,
                    z=0.85
                ),
                center=dict(
                    x=0,
                    y=0,
                    z=0
                )
            )
        ),

        paper_bgcolor="#0B1120",

        font=dict(
            color="#E2E8F0"
        ),

        margin=dict(
            l=0,
            r=0,
            t=60,
            b=0
        ),

        height=700,

        showlegend=True,

        legend=dict(
            bgcolor="rgba(15,23,42,0.8)",
            font=dict(
                color="white",
                size=13
            )
        )
    )

    return fig
