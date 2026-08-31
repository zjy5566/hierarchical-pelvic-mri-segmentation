# Provenance and exclusions

The retained Python source was copied unchanged from the user's specified
`cw2-pt(1)/cw2-pt` folder. No teaching PDF, raw medical volume, model
checkpoint, cache, archive, or AppleDouble file is included.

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

The segmentation comparison contains one MRI slice with Level 3 ground-truth
and model overlays. The architecture figure diagrams the shared U-Net and its
three output levels. Both were exported from transparent PNG originals onto a
white background so that their black labels remain readable in GitHub light
and dark themes; their scientific content was not otherwise altered. Neither
figure contains a visible name, student identifier, patient identifier, or
case identifier.

These figures document the method and a single qualitative example. They are
not a reusable medical dataset, and their inclusion does not grant rights to
the underlying MRI or dataset. They are excluded from the MIT License applied
to the independently authored Python source.

## Authorship statement

The retained student-authored Python source was independently completed and is
solely authored by the repository owner. This statement applies only to the
five Python files identified below; it does not claim ownership of medical
data, medical-image pixels, coursework materials, external dependencies, or
other externally owned material.

NumPy, PyTorch, NiBabel, SciPy, Matplotlib, and tqdm are external dependencies
and are not vendored here. Each remains governed by its own license.

## License scope

The MIT License in `LICENSE` applies only to the following independently
authored Python source files:

- `data.py`
- `model.py`
- `run.py`
- `test.py`
- `utils.py`

It does not apply to original or derived MRI data, medical-image pixels, the
figures in `assets/`, coursework or assessment materials, model checkpoints or
outputs, third-party dependencies, or any other externally owned material.
The figures in `assets/` are provided for project documentation only and are
not licensed for reuse or redistribution by this repository.
