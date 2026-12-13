Brain Tumor Segmentation (3D) & NeuroVision
A 3D brain tumor segmentation and visualization project. The original
segmentation pipeline uses a 3D Attention U-Net to predict three nested
tumor regions from four co-registered MRI modalities. The project has
since been extended with NeuroVision, a local Streamlit dashboard
for multimodal MRI viewing, segmentation overlays, anatomical
exploration, and interactive 3D visualization.
Project scope: The original segmentation pipeline and its
published evaluation results are documented separately from the later
NeuroVision dashboard and BRATS_457 anatomical analysis. The dashboard
visualizes existing NIfTI outputs; its features do not independently
validate the model.

Dataset
The original model documentation describes the Medical Segmentation
Decathlon, Task01_BrainTumour dataset: 750 4D MRI volumes (484
training / 266 testing), sourced from the BraTS 2016/2017 challenge.
Each subject has four co-registered modalities:
- FLAIR
- T1-weighted (T1w)
- T1-weighted with contrast enhancement (T1gd)
- T2-weighted (T2w)
The dataset is approximately 7 GB compressed and is not bundled with the
repository. The original project documentation describes downloading it
through MONAI's downloader; see Setup.
Tumor regions
  Region                         Raw labels combined Meaning
  TC (Tumor Core)                              1 + 4 Necrotic/non-enhancing
core and enhancing tumor

  WT (Whole Tumor)                         1 + 2 + 4 Tumor core and
surrounding edema
ET (Enhancing Tumor)                             4 Enhancing tumor
component
These regions are nested rather than mutually exclusive: ET is contained
within TC, and TC is contained within WT. The output is therefore a
three-channel multi-label prediction, conventionally activated with
sigmoid rather than a mutually exclusive four-class softmax.

Dataset reference: Simpson, A. L. et al. "A large annotated medical
image dataset for the development and evaluation of segmentation
algorithms." Medical Segmentation Decathlon (2019).
http://medicaldecathlon.com/
Design notes
- 3D volumes: The segmentation pipeline operates on full 3D
  volumes rather than treating each slice as an independent 2D image.
- Subject-level splitting: Training and validation splits should
  be made by subject to avoid patient-level leakage.
- Full-volume evaluation: Sliding-window inference is used to
  cover full scans when evaluating or predicting.
- Multiple metrics: Dice and 95th-percentile Hausdorff distance
  (HD95) provide complementary measures of overlap and boundary
  distance.
- Memory-aware processing: Patch and batch sizes need to be
  selected with available GPU memory in mind.
Architecture
The original model is a 3D Attention U-Net implemented with MONAI
(AttentionUnet, spatial_dims=3): four input channels (the MRI modalities) and three output channels (TC, WT, ET), with attention gates
on skip connections.

The original documentation describes random patches for training and
sliding-window inference for full-volume validation and inference.
Attention gates learn to emphasize relevant encoder features when
passing information through skip connections.

MONAI's SegResNet is an alternative architecture that could be evaluated
separately; it is not the architecture documented for the reported
checkpoint.
Repository structure
The following is a working overview of the project layout. Some original
training and legacy directories are retained from the upstream
repository; the current local dashboard is in app/.

BrainTumorAI/
├── Brain-Tumor-Segmentation/
│   ├── app/
│   │   ├── viewer.py
│   │   └── visualization_3d.py
│   ├── checkpoints/
│   ├── configs/
│   ├── data/
│   ├── docs/
│   ├── notebooks/
│   ├── results/
│   ├── scripts/
│   ├── src/
│   ├── app.py
│   ├── data_prep.py
│   ├── inspect_prediction.py
│   ├── run.py
│   ├── test_inference.py
│   ├── requirements.txt
│   └── README.md
├── OpenMAP-T1/
├── data/
│   └── raw/
│       └── Task01_BrainTumour/
│           └── imagesTr/
├── notebooks/
├── check_anatomy_overlap.py
├── inspect_anatomy_labels.py
├── inspect_level3_names.py
└── inspect_parcellation.py

The tree above reflects the folders and filenames identified during
local project review; it is not intended to enumerate every file.
__pycache__/ directories are generated automatically and are omitted.
Main local application files
- Brain-Tumor-Segmentation/app/viewer.py --- Streamlit dashboard,
  MRI slice visualization, segmentation display, and anatomical
  exploration.
- Brain-Tumor-Segmentation/app/visualization_3d.py --- 3D brain and
  tumor visualization, including loading and processing MRI,
  segmentation, and parcellation volumes.
- check_anatomy_overlap.py --- subject-specific tumor/anatomy
  overlap analysis.
- inspect_anatomy_labels.py --- anatomical label inspection.
- inspect_level3_names.py --- Level 3 anatomical name inspection.
- inspect_parcellation.py --- parcellation volume inspection.
The original repository also documents a training/inference pipeline
under src/, configuration presets under configs/, dataset
preparation through data_prep.py, and earlier notebooks/scripts
retained for reference. Check the actual local files before running any
of the original pipeline commands below.
Pretrained weights
The original README identifies the checkpoint associated with its
published evaluation as:
- Hugging Face:
  https://huggingface.co/motazalqaoud/brain-tumor-segmentation-weights
- GitHub Release:
  https://github.com/motazalqaoud/Brain-Tumor-Segmentation/releases/tag/v2.1.0
- Related model-card/download tools:
  https://github.com/motazalqaoud/open-source-model-weights
The documented best_model.pth is approximately 90.2 MB, has 23,634,533
parameters, and was trained for 100 epochs. Its reported validation mean
Dice is 0.8031. The original README describes the state dictionary as
being stored under model_state_dict.

Example checkpoint loading, if using that published checkpoint format:

from huggingface_hub import hf_hub_download
import torch

path = hf_hub_download(
    "motazalqaoud/brain-tumor-segmentation-weights",
    "best_model.pth",
)
checkpoint = torch.load(path, map_location="cpu")
state_dict = checkpoint["model_state_dict"]

Place the checkpoint at checkpoints/best_model.pth only if that is the
location expected by the pipeline you are running. The original
documentation warns that assets in releases v1.0.0 and v2.0.0 belong
to earlier pipelines and should not be confused with the v2.1.0
checkpoint.

Attribution: The original segmentation repository, model
implementation, pretrained weights, and reported evaluation belong to
the original project author. The NeuroVision dashboard and local
anatomical integration are subsequent extensions.
Setup
The following setup commands describe the original repository workflow.
Confirm that the relevant files and commands exist in your current
checkout before running them.

git clone https://github.com/motazalqaoud/Brain-Tumor-Segmentation
cd Brain-Tumor-Segmentation
pip install -r requirements.txt

The original dataset preparation command is:

python data_prep.py --root_dir ./data

The original documentation says this creates
./data/Task01_BrainTumour/ with imagesTr/ and labelsTr/ data. The
dataset is not included in the repository.
Local environment and dependencies
The local NeuroVision dashboard imports and uses:
- PyTorch and MONAI for the segmentation/model ecosystem.
- NiBabel and NumPy for NIfTI volume handling and numerical
  operations.
- Matplotlib and Pandas for slice visualization and tabular data.
- Streamlit for the dashboard.
- Plotly for interactive 3D visualization.
- SciPy for image-processing operations.
- scikit-image for surface extraction.
The current local requirements.txt was prepared with these packages:

torch>=2.1.0
monai>=1.3.0
nibabel>=5.1.0
numpy>=1.24.0
matplotlib>=3.7.0
pandas>=2.0.0
streamlit>=1.30.0
plotly>=5.18.0
scipy>=1.11.0
scikit-image>=0.22.0

These are minimum-version requirements, not a fully pinned reproducible
environment. The local development setup uses Python 3.14.7 and
CPU-based PyTorch. Compatibility should be verified in a clean
environment before treating this list as a tested installation recipe.
Avoid upgrading a working environment blindly.
Training
The original README documents the following training command:

python src/train.py --data_dir ./data/Task01_BrainTumour --epochs 150

It describes mixed-precision training (AMP), sigmoid-based Dice loss for
the nested regions, cosine learning-rate annealing, checkpoint selection
by mean validation Dice, and periodic full-volume sliding-window
validation (documented default interval: five epochs).

The original documentation states that a GPU with approximately 8--16 GB
VRAM is needed for a practical full training run. CPU execution may be
useful for a small pipeline smoke test, but is not a substitute for a
full training run.

For GPU clusters using SLURM, the upstream repository documents
slurm/train_job.slurm as a starting point. Edit cluster-specific
module names and paths before submission.

These are upstream pipeline instructions, not a claim that training was
performed in the current NeuroVision environment.
Evaluation
The original README documents this evaluation command:

python src/evaluate.py \
  --data_dir ./data/Task01_BrainTumour \
  --checkpoint checkpoints/best_model.pth

It reports per-region Dice and HD95 on held-out full volumes using
sliding-window inference.
Original reported held-out results
  Region          Dice   HD95 (mm)
  TC            0.7915       14.18
WT            0.8712       15.80
ET            0.7582        7.53
Mean Dice     0.8069         ---

These figures are reproduced from the original repository documentation.
They are not independently reproduced here and should not be attributed
to the BRATS_457 local visualization or anatomical overlap analysis.
Inference on a new scan
The original README documents the following prediction command:

python src/predict.py \
  --image path/to/subject_4mod.nii.gz \
  --checkpoint checkpoints/best_model.pth \
  --output segmentation.nii.gz

The documented input is a single four-channel 4D NIfTI volume in
(H, W, D, 4) layout. The output is a segmentation NIfTI that can be
inspected alongside the MRI in a NIfTI viewer such as 3D Slicer or
ITK-SNAP. If modalities are stored separately, they must be stacked in
the expected order first.

Verify that the local src/predict.py and its command-line arguments
match this documentation before use.
NeuroVision dashboard
NeuroVision is the local Streamlit application added to the project.
It brings together MRI visualization, saved tumor segmentation outputs,
OpenMAP-T1 anatomical labels, and interactive 3D reconstruction.
Dashboard capabilities
1. Multimodal MRI viewer: Explore FLAIR, T1, T1gd, and T2 MRI
   modalities and navigate through image slices.
2. Segmentation visualization: Display tumor segmentation overlays
   and inspect tumor regions in the MRI views.
3. Anatomical exploration: Inspect OpenMAP-T1 Level 3 parcellation
   labels and corresponding anatomical names.
4. 3D visualization: Explore reconstructed brain anatomy and tumor
   regions interactively using Plotly.
5. Anatomical overlap analysis: Compare the subject's tumor mask
   with anatomical parcellation regions.
Launching NeuroVision
From the Brain-Tumor-Segmentation/ directory, activate the intended
Python environment and run:

streamlit run app/viewer.py

The application opens in a browser. The local dashboard is launched
through app/viewer.py; this is distinct from the original Gradio
app.py entry point described in the upstream README.
Required local data
The current app/visualization_3d.py defines paths relative to the
outer BrainTumorAI/ project directory and the inner
Brain-Tumor-Segmentation/ repository:
  Data                                Expected path
  BRATS_457 MRI                       BrainTumorAI/data/raw/Task01_BrainTumour/imagesTr/BRATS_457.nii.gz

  BRATS_457 segmentation              BrainTumorAI/Brain-Tumor-Segmentation/results/BRATS_457_segmentation.nii.gz
OpenMAP-T1 Level 3 parcellation     BrainTumorAI/OpenMAP-T1/data/output/BRATS_457_T1/parcellated/BRATS_457_T1_Type1_Level3.nii.gz
The files must exist at those locations for the corresponding dashboard
features to load. MRI, segmentation, and parcellation volumes must have
compatible spatial geometry and be correctly aligned before interpreting
overlays or overlap measurements.
OpenMAP-T1 anatomical parcellation
The local project integrates OpenMAP-T1 Type 1 Level 3 parcellation data
for subject BRATS_457. This provides anatomical context alongside the
tumor segmentation.

The integration supports:
- Loading the subject-specific parcellation NIfTI volume.
- Inspecting unique label values and their distributions.
- Examining Level 3 anatomical region names.
- Exploring parcellated anatomical structures in the dashboard.
- Comparing tumor masks with anatomical regions.
Inspection scripts
  Script                              Purpose
  inspect_anatomy_labels.py         Inspects anatomical label values
and distributions.

  inspect_level3_names.py           Inspects Level 3 anatomical names.

  inspect_parcellation.py           Inspects the parcellation volume.
check_anatomy_overlap.py          Checks spatial overlap between
tumor segmentation and anatomical
regions.
Run these scripts from the outer BrainTumorAI/ directory if their path
handling expects the project root. Check each script's own usage and
imports before execution.
BRATS_457 tumor--anatomy overlap
The local analysis reported the following overlap values for BRATS_457:

  Tumor component     Reported overlap
  Overall tumor                 94.77%
Tumor core                    95.22%
Edema                         88.91%
Enhancing tumor               99.56%

These are subject-specific spatial overlap measurements from the local
analysis. They are not Dice scores, model accuracy, sensitivity,
clinical validation, or evidence of generalization to other subjects.
The interpretation depends on the overlap definition and correct spatial
alignment of the source volumes.
Results and screenshots
The original repository includes a held-out TC/WT/ET prediction example at:

results/tc_wt_et_prediction_example.png

The original caption describes a FLAIR slice, ground truth, and model
prediction, with colors distinguishing WT, TC, and ET. Keep this image
and its original caption only if the file is present and the image
corresponds to the cited experiment.

For the NeuroVision extension, add current screenshots of: - The
dashboard overview. - Multiplanar MRI and tumor overlays. - Anatomical
label exploration. - Interactive 3D reconstruction.

Do not label a BRATS_457 visualization as a held-out test result unless
its evaluation status is confirmed.
Limitations and disclaimer
This is a research and portfolio project, not a medical device. It
has not been prospectively validated or reviewed by a regulatory body
and must not be used to make, defer, or replace a medical diagnosis or
treatment decision.

BraTS-derived datasets represent a limited set of institutions and
scanner protocols. A model trained on these data should not be assumed
to generalize to arbitrary clinical scanners or patient populations
without further validation. Clinical interpretation requires qualified
clinicians and the full clinical context.

Anatomical overlap percentages from one subject do not establish
segmentation performance or clinical validity.
Technology stack
  Tool                                Purpose
  MONAI                               Medical imaging transforms, 3D
networks, and sliding-window
inference

  PyTorch                             Deep learning

  NiBabel                             NIfTI input/output

  NumPy                               Numerical and volume operations

  Pandas                              Tabular data handling

  Matplotlib                          MRI slice visualization

  Streamlit                           NeuroVision dashboard

  Plotly                              Interactive 3D visualization

  SciPy                               Image processing

  scikit-image                        3D surface extraction
OpenMAP-T1                          Anatomical parcellation
Original project author and attribution
The original repository identifies Motaz Alqaoud, PhD as its author:
- PhD in Biomedical Engineering, focused on medical image analysis and
  deep learning.
- Senior AI/ML Engineer specializing in medical imaging, segmentation
  models, and clinical AI systems.
- GitHub: https://github.com/motazalqaoud
- LinkedIn: https://linkedin.com/in/motazalqaoud
This README retains attribution for the original repository,
segmentation pipeline, pretrained checkpoint, and original reported
metrics. NeuroVision and the local OpenMAP-T1 integration are subsequent
project extensions.
License
The original repository specifies the MIT License. See the
repository's LICENSE file for the license text and
applicable terms. Retain the original license and copyright notice when
redistributing or modifying the upstream project.