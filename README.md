# Hierarchical Pelvic MRI Segmentation

This is a source-preserving, data-free staging copy of the original project in:

```text
MPHY0041_Machine Learning in Medical Imaging/cw2-pt(1)/cw2-pt
```

The five Python files are copied byte-for-byte from that folder. Their original
names, line endings, architecture, label mapping, split logic, paths,
hyperparameters, and evaluation code have not been reorganized or rewritten.
See `SOURCE_CHECKSUMS.sha256` for the recorded hashes.

The retained student-authored Python source was independently completed and is
solely authored by the repository owner.

## Included original files

- `data.py`
- `model.py`
- `run.py`
- `test.py`
- `utils.py`

Install the retained direct dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Data and generated files are intentionally excluded

The original code expects these relative locations:

```text
data/          paired image and mask NIfTI volumes
history/       model checkpoints
test_results/  generated evaluation figures
```

Those directories are ignored and are not included here. The original NIfTI
files, checkpoint, result image, and course `instruction.pdf` remain only in the
private coursework folder. Only use data that you are authorized to process.

## Important preserved limitations

- `data.py` independently sorts image and mask lists; users must verify that
  filenames align correctly before training.
- The raw-label mapping is dataset-specific and must not be assumed portable.
- The train/validation/test split and all hyperparameters remain exactly as in
  the selected source.
- This 2D research code is not validated for clinical use.
- Public release still requires confirmation of the course-sharing,
  institutional, dataset, and third-party conditions described in
  `LICENSE_PENDING.md`.
