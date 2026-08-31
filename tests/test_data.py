from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from data import PelvicDataset, discover_pairs, map_labels


def _save_nifti(path: Path, values, affine=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.eye(4) if affine is None else affine
    nib.save(nib.Nifti1Image(np.asarray(values), affine), str(path))


def test_discovers_supported_names_and_ignores_appledouble(tmp_path):
    image = np.zeros((8, 8, 2), dtype=np.float32)
    mask = np.zeros((8, 8, 2), dtype=np.int16)
    mask[2:6, 2:6, 0] = 4

    _save_nifti(tmp_path / "site_a" / "case002_img.nii.gz", image)
    _save_nifti(tmp_path / "site_a" / "case002_mask.nii.gz", mask)
    _save_nifti(tmp_path / "site_b" / "case001_image.nii", image)
    _save_nifti(tmp_path / "site_b" / "case001_seg.nii", mask)
    _save_nifti(tmp_path / "imagesTr" / "case003.nii.gz", image)
    _save_nifti(tmp_path / "labelsTr" / "case003.nii.gz", mask)

    # These are intentionally invalid NIfTI payloads: discovery must skip them.
    (tmp_path / "site_a" / "._case002_img.nii.gz").write_bytes(b"metadata")
    macos = tmp_path / "__MACOSX"
    macos.mkdir()
    (macos / "case999_image.nii").write_bytes(b"metadata")

    pairs = discover_pairs(tmp_path)
    assert [case_id for case_id, _, _ in pairs] == [
        "case003",
        "site_a/case002",
        "site_b/case001",
    ]
    assert all("._" not in str(path) for _, image_path, mask_path in pairs for path in (image_path, mask_path))


def test_unmatched_case_fails_instead_of_silent_positional_pairing(tmp_path):
    volume = np.zeros((4, 4, 2), dtype=np.float32)
    _save_nifti(tmp_path / "case001_image.nii.gz", volume)
    _save_nifti(tmp_path / "case002_mask.nii.gz", volume)

    with pytest.raises(ValueError, match="Unmatched NIfTI cases"):
        discover_pairs(tmp_path)


@pytest.mark.parametrize(
    ("mask_shape", "mask_affine", "message"),
    [
        ((8, 7, 2), np.eye(4), "Shape mismatch"),
        ((8, 8, 2), np.diag([2.0, 1.0, 1.0, 1.0]), "Affine mismatch"),
    ],
)
def test_dataset_validates_pair_geometry(tmp_path, mask_shape, mask_affine, message):
    image = np.zeros((8, 8, 2), dtype=np.float32)
    mask = np.zeros(mask_shape, dtype=np.int16)
    _save_nifti(tmp_path / "case001_image.nii.gz", image)
    _save_nifti(tmp_path / "case001_mask.nii.gz", mask, mask_affine)

    with pytest.raises(ValueError, match=message):
        PelvicDataset(tmp_path, mode="train", val_split=0, test_split=0)


def test_synthetic_dataset_and_hierarchical_label_mapping(tmp_path):
    image = np.arange(8 * 8 * 2, dtype=np.float32).reshape(8, 8, 2)
    mask = np.zeros((8, 8, 2), dtype=np.int16)
    mask[1:3, 1:3, 0] = 4
    mask[3:5, 3:5, 0] = 5
    mask[5:7, 5:7, 0] = 7
    _save_nifti(tmp_path / "case001_img.nii.gz", image)
    _save_nifti(tmp_path / "case001_mask.nii.gz", mask)

    dataset = PelvicDataset(
        tmp_path,
        mode="train",
        img_size=16,
        val_split=0,
        test_split=0,
        seed=7,
    )
    img, (l1, l2, l3) = dataset[0]
    assert img.shape == (1, 16, 16)
    assert l1.shape == l2.shape == l3.shape == (16, 16)
    assert set(l1.unique().tolist()).issubset({0, 1})
    assert set(l2.unique().tolist()).issubset({0, 1, 2})
    assert set(l3.unique().tolist()).issubset({0, 1, 2})

    raw = np.array([[0, 4, 5, 7, 8, 1]])
    mapped_l1, mapped_l2, mapped_l3 = map_labels(raw)
    np.testing.assert_array_equal(mapped_l1, [[0, 1, 1, 1, 1, 1]])
    np.testing.assert_array_equal(mapped_l2, [[0, 1, 1, 2, 2, 0]])
    np.testing.assert_array_equal(mapped_l3, [[0, 1, 2, 0, 0, 0]])
