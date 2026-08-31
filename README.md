# Hierarchical Pelvic MRI Segmentation

A 2D PyTorch pipeline for coarse-to-fine, prostate-centric pelvic MRI
segmentation with deep supervision, optional hierarchical guidance, and
cross-level consistency.

This repository implements **hierarchical semantic segmentation**, not clinical
grading or staging. It predicts progressively finer label spaces from
single-channel MRI slices: annotated foreground, grouped target-versus-danger
regions, and fine TZ/CG masks.

<a href="assets/segmentation-comparison.jpg">
  <img src="assets/segmentation-comparison.jpg" alt="Ground truth and Level 3 segmentation overlays from the baseline, implicit hierarchy, guided hierarchy, and proposed consistency model" width="100%">
</a>

*Qualitative Level 3 comparison on one selected MRI slice. Red denotes TZ and
cyan denotes CG. The columns show ground truth, M0 Baseline, M1 Implicit,
M2 Guided, and M3 Proposed. This image demonstrates output behaviour; it is not
a numerical benchmark or a claim of clinical performance.*

## What is hierarchical here?

The same raw mask is reorganized into three nested learning objectives:

| Level | Output classes | Raw-label mapping | Purpose |
| --- | --- | --- | --- |
| **L1: macro detection** | background / annotated foreground | `0` / any value `> 0` | Locate the broad labelled anatomy |
| **L2: grouped regions** | background / Target / Danger | `4,5 → Target`; `7,8 → Danger` | Group the retained raw labels into two internal learning classes |
| **L3: fine anatomy** | background / TZ / CG | `4 → TZ`; `5 → CG` | Resolve the final prostate tissue classes |

The official dataset ontology maps labels `1–8` to bladder, bone, obturator
internus, transition zone, central gland, rectum, seminal vesicle, and
neurovascular bundle. The retained code groups labels `7` and `8` under the
internal name **Danger** for L2, but that implementation label is not a clinical
risk classification. At L2 and L3, structures outside the mappings shown above
are treated as background.

This is therefore more precise than calling the project a complete pelvic
multi-organ segmenter: the finest output distinguishes TZ and CG, while other
labelled structures contribute only to the coarser objectives.

## Model

<a href="assets/hierarchical-unet-architecture.jpg">
  <img src="assets/hierarchical-unet-architecture.jpg" alt="Shared 2D U-Net with three decoder-level segmentation heads, skip connections, upsampling, and coarse-to-fine guidance" width="100%">
</a>

*The shared 2D U-Net produces L1, L2, and L3 logits at progressively higher
decoder resolutions. When guidance is enabled, each coarser softmax prediction
is upsampled and concatenated with the next decoder feature map.*

`DeepSupervisionUNet` uses one encoder-decoder rather than three independent
cascaded networks:

1. The L1 head predicts two classes from the `64 × 64` decoder feature map.
2. Its probabilities can guide the L2 three-class head at `128 × 128`.
3. The L2 probabilities can then guide the final L3 three-class head at
   `256 × 256`.
4. L1 and L2 are resized, so all three outputs are returned at the input
   resolution for supervision and evaluation.

The training objective combines level-specific supervision with one explicit
cross-level constraint:

```text
total = 0.2 × L1 + 0.5 × L2 + 1.0 × L3 + λ × consistency

L1          = Dice loss
L2, L3      = focal loss + Dice loss
consistency = MSE(P(L2 Target), P(L3 TZ) + P(L3 CG))
```

The consistency term links L2 and L3 only; the retained implementation does not
add a separate L1–L2 consistency loss.

### Experiment variants

| Configuration | Deep supervision | Coarse-to-fine guidance | L2–L3 consistency |
| --- | :---: | :---: | :---: |
| **M0 Baseline** | No | No | No |
| **M1 Implicit** | Yes | No | No |
| **M2 Guided** | Yes | Yes | No |
| **M3 Proposed** | Yes | Yes | Yes |

M0 uses `BaseUNet` and predicts L3 directly. M1–M3 use the shared
`DeepSupervisionUNet`; they isolate the effects of hierarchical supervision,
explicit guidance, and the consistency penalty.

## Quick start

```bash
git clone https://github.com/zjy5566/hierarchical-pelvic-mri-segmentation.git
cd hierarchical-pelvic-mri-segmentation

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

The code automatically uses CUDA when available and otherwise runs on CPU.

## Prepare authorized data

This project uses the public **Male Pelvic MR Dataset 2**, published on Zenodo
as [Cross-institution Male Pelvic Structures](https://doi.org/10.5281/zenodo.7013610).
The official record describes 589 T2-weighted MRI volumes from seven studies,
with manually reviewed annotations for eight pelvic structures. It also
provides `trial.txt` and `institution.txt` for study and institution indexing.

The Zenodo record requests acknowledgement of the associated work:
[Li et al., “Prototypical few-shot segmentation for cross-institution male
pelvic structures with spatial registration”](https://doi.org/10.1016/j.media.2023.102935).

The dataset is publicly downloadable, but the current Zenodo record does not
display an explicit entry in its **Rights → License** field. Public access is
therefore not treated here as an MIT grant or unrestricted redistribution
permission. Download the data from the official record, retain its attribution,
and verify the applicable terms before use or redistribution.

Place paired image and mask NIfTI volumes under `data/`. Files are discovered
recursively; image filenames must contain `image` or `img`, while masks must
contain `mask` or `seg`.

```text
hierarchical-pelvic-mri-segmentation/
├── data/
│   ├── case001_image.nii.gz
│   ├── case001_mask.nii.gz
│   ├── case002_image.nii.gz
│   └── case002_mask.nii.gz
├── run.py
└── test.py
```

The retained loader sorts image and mask paths independently and pairs them by
position. Verify the sorted filenames before training; matching counts alone do
not guarantee correct case pairing. It does not verify case IDs, shapes,
affines, or orientations, so every pair must already be spatially aligned and
must share the same slice axis.

### Preprocessing

- Volumes are split at case level with seed `42`: approximately 70% training,
  15% validation, and 15% testing.
- Each volume is processed as 2D slices along the final array axis.
- Training uses labelled slices only; validation and testing retain all slices.
- Slices are resized to `256 × 256`.
- Intensities are clipped to the `0.5–99.5` percentiles, z-score normalized,
  and clipped again to `[-5, 5]`.
- With probability `0.8`, training applies rotation (`±5°`), translation
  (`±15` pixels), and scaling (`0.9–1.1`).

With the default integer split calculation, at least seven paired volumes are
needed to place one case in both validation and testing. Smaller datasets can
produce empty loaders and require changes to the split logic.

The code itself uses numeric labels rather than anatomical names. The sequence
and ontology stated above come from the official dataset record; retain that
mapping when preparing NIfTI pairs.

## Train

```bash
python run.py
```

The retained default configuration trains **M0 Baseline only**. To run the full
ablation, enable the commented configurations at the bottom of `run.py`:

```python
experiments = [
    ('M0_Baseline', 'baseline', False, 0.0),
    ('M1_Implicit', 'proposed', False, 0.0),
    ('M2_Guided',   'proposed', True,  0.0),
    ('M3_Proposed', 'proposed', True,  CONSISTENCY_W),
]
```

The bundled settings use Adam, learning rate `1e-4`, batch size `16`, and
`50` epochs. `ReduceLROnPlateau` monitors validation L3 foreground Dice, and the
best checkpoint for each experiment is written to `history/`.

## Evaluate and visualize

Enable the matching entries in `test_configs` at the bottom of `test.py`, then
run:

```bash
python test.py
```

Evaluation loads the corresponding checkpoints from `history/`, prints
per-class Dice and IoU, and saves an L3 overlay comparison for up to ten
unseeded random test slices in `test_results/`. Because testing retains every
slice, the sample can include background-only images. Checkpoint names include
the experiment name, learning rate, and epoch count, so training and evaluation
settings must match.

## Code map

| Path | Purpose |
| --- | --- |
| `data.py` | NIfTI discovery, case split, 2D slice loading, augmentation, normalization, and hierarchical label mapping |
| `model.py` | Baseline U-Net and three-head deeply supervised U-Net with optional prediction guidance |
| `utils.py` | Dice/IoU metrics, focal and Dice losses, cross-level consistency, and result plotting |
| `run.py` | Experiment configuration, training, validation, checkpointing, and learning-rate scheduling |
| `test.py` | Checkpoint loading, quantitative evaluation, and qualitative L3 comparison |
| `assets/` | Architecture and qualitative segmentation figures used in this README |
| `SOURCE_CHECKSUMS.sha256` | Integrity record for the five retained Python source files |

## Scope and limitations

- This is a 2D research implementation, not a 3D segmentation network.
- It is prostate-centric and does not produce fine labels for every pelvic
  organ or tissue.
- The code calls the L2 group formed from seminal-vesicle and neurovascular-
  bundle labels **Danger**; this is only an internal class name and must not be
  interpreted as a clinical risk label.
- Data, checkpoints, full quantitative results, and the original coursework
  report are not distributed.
- The displayed comparison is one qualitative example and cannot establish
  generalization or statistical superiority.
- `test.py` currently requests three-class metrics at every level even though
  L1 has two output classes. L1 class-wise and foreground-mean results should
  not be reported without correcting that evaluator configuration.
- Empty-class slices receive a smoothed score of `1`; slice-wise averages
  should therefore be interpreted carefully.
- The implementation is not clinically validated and must not be used for
  diagnosis or treatment decisions.

<details>
<summary>Preserved-source notes</summary>

The five Python files are retained byte-for-byte from the selected submitted
project folder. Their architecture, labels, split logic, paths, hyperparameters,
and evaluation behaviour have not been rewritten for this public copy.

Verify them with:

```bash
shasum -a 256 -c SOURCE_CHECKSUMS.sha256
```

</details>

## Data and license

The public Cross-institution Male Pelvic Structures NIfTI data is not
redistributed in this repository; obtain it from the official Zenodo record.
Model checkpoints, generated result directories, course instructions, and the
full report are also excluded. The two images in `assets/` are retained only to
explain the method and show a qualitative output; they are not a reusable
medical dataset and do not grant rights to the underlying MRI.

The independently authored Python source in `data.py`, `model.py`, `run.py`,
`test.py`, and `utils.py` is available under the [MIT License](LICENSE). The
MIT License does **not** cover the original or processed MRI data, medical-image
pixels or figures in `assets/`, coursework materials, model outputs, or
third-party dependencies. See [NOTICE.md](NOTICE.md) for the complete scope and
exclusions.
