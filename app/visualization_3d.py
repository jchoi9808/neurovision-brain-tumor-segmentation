
import nibabel as nib
import numpy as np
import plotly.graph_objects as go

from scipy.ndimage import (
    gaussian_filter,
    binary_closing,
    binary_fill_holes
)
from skimage import measure

SEG_PATH = "results/BRATS_457_segmentation.nii.gz"
MRI_PATH = "../data/raw/Task01_BrainTumour/imagesTr/BRATS_457.nii.gz"


def create_3d_figure():

    seg = nib.load(SEG_PATH).get_fdata().astype(np.uint8)

    mri = nib.load(MRI_PATH).get_fdata(dtype=np.float32)

    # Extract the brain region from the MRI
    brain_mask = np.any(mri != 0, axis=-1)

    # Refine the 3D anatomical mask
    brain_mask = binary_closing(
        brain_mask,
        iterations=2
    )

    brain_mask = binary_fill_holes(brain_mask)

    # Keep only the largest connected component
    components = measure.label(brain_mask, connectivity=3)
    sizes = np.bincount(components.ravel())
    largest_component = np.argmax(sizes[1:]) + 1

    brain_mask = components == largest_component

    # Remove only tiny components for visualization
    cleaned_seg = np.zeros_like(seg)

    for label in [1, 2, 4]:
        mask = (seg == label)

        components = measure.label(mask, connectivity=3)
        sizes = np.bincount(components.ravel())

        keep = sizes >= 200
        keep[0] = False

        cleaned_seg[
            np.isin(components, np.where(keep)[0])
        ] = label

    regions = {
        "Edema": 2,
        "Tumor Core": 1,
        "Enhancing Tumor": 4,
    }

    colors = {
        "Edema": "#38BDF8",
        "Tumor Core": "#F59E0B",
        "Enhancing Tumor": "#EF4444",
    }

    fig = go.Figure()

    # Generate a smooth 3D brain surface
    brain_smooth = gaussian_filter(
        brain_mask.astype(np.float32),
        sigma=1.0
    )

    vertices, faces, _, _ = measure.marching_cubes(
        brain_smooth,
        level=0.5,
        step_size=2
    )

    fig.add_trace(go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color="#94A3B8",
        opacity=0.12,
        name="Brain Anatomy",
        lighting=dict(
            ambient=0.6,
            diffuse=0.7,
            specular=0.2,
            roughness=0.8
        ),
        hoverinfo="skip"
    ))

    for name, label in regions.items():

        mask = (cleaned_seg == label).astype(np.uint8)

        if mask.sum() == 0:
            continue

        smoothed_mask = gaussian_filter(
            mask.astype(np.float32),
            sigma=1.0
        )

        vertices, faces, _, _ = measure.marching_cubes(
            smoothed_mask,
            level=0.5,
            step_size=1
        )

        fig.add_trace(
            go.Mesh3d(
                x=vertices[:, 0],
                y=vertices[:, 1],
                z=vertices[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color=colors[name],
                opacity=0.85,
                name=name,
                lighting=dict(
                    ambient=0.45,
                    diffuse=0.85,
                    specular=0.35,
                    roughness=0.65,
                    fresnel=0.15
                ),
                lightposition=dict(
                    x=100,
                    y=200,
                    z=150
                )
            )
        )

    fig.update_layout(
        title=dict(
            text="3D Brain Tumor Segmentation",
            x=0.5,
            font=dict(size=22, color="#E2E8F0")
        ),
        scene=dict(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        zaxis=dict(visible=False),
        aspectmode="data",
        bgcolor="#0B1020",
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.2),
            center=dict(x=0, y=0, z=0)
            )
        ),
        paper_bgcolor="#0B1020",
        font=dict(color="#E2E8F0"),
        margin=dict(l=0, r=0, t=60, b=0),
        height=700,
        showlegend=True,
        legend=dict(
            bgcolor="rgba(15,23,42,0.8)",
            font=dict(color="white", size=13)
        ),
    )

    return fig
