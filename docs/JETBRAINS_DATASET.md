# JetBrains Research Template Generation data

LionAI uses JetBrains-Research/template-generation as its first external real-repository
source for project-structure supervision.

- Dataset: https://huggingface.co/datasets/JetBrains-Research/template-generation
- Configurations: py, java, kt, android
- Dataset card reports 565 Python, 81 Java, 19 Kotlin and 17 Android examples.
- Dataset splits: train is used for training; test is kept separately for evaluation.
- Source repositories are reported under MIT, Apache-2.0, BSD-3-Clause and BSD-2-Clause.

## Imported data

The importer combines each repository description and topics with the repository's actual
Git tree paths. It stores a prompt, normalized project name, and relative directory/file
paths. It does not download source-code blobs, README contents, build artifacts, credentials
or file contents.

Only records whose declared license matches the dataset card's allowlist are accepted.
Repository name, license, dataset configuration/split and source URL are retained as
provenance metadata.

## Run locally

    pip install -e ".[training]"
    $env:GITHUB_TOKEN = "YOUR_GITHUB_TOKEN"
    python scripts/import_jetbrains_dataset.py
    python -m lionai.data_split

A GitHub token is recommended to avoid unauthenticated API rate limits. The token is read
from GITHUB_TOKEN or GH_TOKEN and is never written to dataset files.

Outputs:
- instruction_batch_jetbrains.jsonl: training split only
- evaluation_jetbrains.jsonl: manually verified test split
- jetbrains_import_report.json: accepted/skipped record report

The importer filters secrets-like paths, dependency folders and generated build output.
It keeps at most 250 file paths per repository by default.

## Limitations

The benchmark is weighted heavily toward Python and has comparatively few Java, Kotlin
and Android examples. It does not cover every software domain or language. LionAI retains
its synthetic seed examples and should add separately reviewed data for other domains.
A successful import does not prove that the tiny scratch model can learn high-quality
project generation.
