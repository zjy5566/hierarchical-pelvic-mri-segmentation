# Contributing

[简体中文](CONTRIBUTING.zh-CN.md)

Thank you for helping improve this research-code repository. Bug fixes,
documentation corrections, tests, and small reproducibility improvements are
welcome. Please discuss substantial changes in an issue before opening a pull
request.

## Development setup

Use Python 3.10-3.12 in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest
```

Pull requests should keep the data-free tests passing and add a focused test
for corrected behaviour. Avoid unrelated formatting or architecture changes.

## Medical-data safety

Do not commit or attach NIfTI volumes, patient information, screenshots with
identifiers, model checkpoints trained on restricted data, or credentials.
Use synthetic arrays and synthetic NIfTI files in tests and bug reports. Refer
to the official dataset by DOI instead of redistributing it through this
repository.

## Pull requests

In the description, explain:

1. the problem and intended behaviour;
2. the implementation choice;
3. the tests you ran; and
4. whether the change affects data handling, metrics, or saved checkpoints.

By contributing independently authored code, you agree that it may be
distributed under the repository's MIT License. Do not submit third-party code
or assets unless their provenance and compatible license are documented.
