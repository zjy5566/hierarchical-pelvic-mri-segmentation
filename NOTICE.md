# Provenance and exclusions

[简体中文](NOTICE.zh-CN.md)

The project began from Python source in the author's specified
`cw2-pt(1)/cw2-pt` folder. The current public version adds defensive data
pairing and validation, deterministic controls, command-line options, corrected
level-wise evaluation, synthetic tests, and project metadata. The original
source hashes remain recorded in `ORIGINAL_SOURCE_CHECKSUMS.sha256`; current
source hashes are recorded in `SOURCE_CHECKSUMS.sha256`. No teaching PDF, raw
medical volume, model checkpoint, cache, archive, or AppleDouble file is
included.

The project uses the public **Male Pelvic MR Dataset 2**, whose official Zenodo
record is titled **Cross-institution Male Pelvic Structures**:

- https://doi.org/10.5281/zenodo.7013610

The record describes 589 T2-weighted MRI volumes from seven studies and eight
manually annotated structures. It requests acknowledgement of Li et al.,
“Prototypical few-shot segmentation for cross-institution male pelvic
structures with spatial registration”:

- https://doi.org/10.1016/j.media.2023.102935

The data is publicly downloadable, but the current Zenodo record does not
display an explicit dataset license in its Rights section. Public access does
not place the data under this repository's MIT License. No dataset files are
redistributed here; users must verify and comply with the source record's
applicable terms and attribution requirements.

The following author-provided figures are included for project documentation:

- `assets/segmentation-comparison.jpg`
- `assets/hierarchical-unet-architecture.jpg`

The segmentation comparison contains one MRI slice from the public dataset with
Level 3 ground-truth and model overlays. It is displayed with the dataset DOI
and associated paper DOI in the README. The architecture figure is an
independently authored diagram of the shared U-Net and its three output levels.
Both were exported from transparent PNG originals onto a white background so
that their black labels remain readable in GitHub light and dark themes; their
scientific content was not otherwise altered. Neither figure contains a
visible name, student identifier, patient identifier, or case identifier.

These figures document the method and a single qualitative example. The
architecture figure is covered by the MIT License. The medical-image pixels in
the segmentation comparison remain governed by the source dataset's applicable
terms; displaying the figure here does not place the underlying MRI or dataset
under MIT or make it a reusable medical dataset.

## Authorship statement

The student-authored code and architecture diagram were independently completed
and are solely authored by the repository owner. This statement does not claim
ownership of medical data, medical-image pixels, coursework materials, external
dependencies, or other externally owned material.

NumPy, PyTorch, NiBabel, SciPy, Matplotlib, and tqdm are external dependencies
and are not vendored here. Each remains governed by its own license.

## License scope

The MIT License in `LICENSE` applies to the independently authored code and
project materials, including:

- `data.py`
- `model.py`
- `run.py`
- `test.py`
- `utils.py`
- `tests/`
- `.github/`
- the non-image project documentation and metadata
- `assets/hierarchical-unet-architecture.jpg`

It does not apply to original or processed MRI data, medical-image pixels in
`assets/segmentation-comparison.jpg`, coursework or assessment materials,
model checkpoints or outputs derived from external data, third-party
dependencies, or any other externally owned material. The qualitative figure
is provided for public project documentation with source attribution; this
repository does not grant additional reuse rights to its underlying MRI.
