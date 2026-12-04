# LionAI

LionAI Forge is a CPU-first project-structure generator. Describe an application in natural
language and LionAI asks a local GGUF model to design a project name and a complete,
technology-agnostic directory/file tree. It supports Python, Flask, FastAPI, Node.js, React,
Rust, C/C++, Go, Java, PHP, .NET, mobile, game, data/ML, static sites and mixed repositories.

## Runtime design

- Runs locally through llama.cpp server or LM Studio OpenAI-compatible endpoints.
- GGUF weights are separate artifacts; model binaries are not committed.
- CPU-first defaults, bounded context/output and schema-validated planning.
- Safe scaffold mode creates directories and empty files only; generated code is never executed.
- A deterministic technology-aware fallback is available when the model server is offline.

## Retrieval-assisted planning

Before asking the model, LionAI retrieves a small number of curated examples from its local
JSONL catalog. Retrieval is restricted to the detected technology profile so, for example,
a Flask request is not prompted with a Unity or Rust repository. Examples are guidance, not
templates copied blindly: the model is instructed to adapt them to the request.

If the model endpoint is unavailable or returns invalid output, the offline fallback combines
the detected profile's baseline files with the closest same-profile catalog example. This
provides a more useful starter tree than a generic folder list while keeping execution fully
local and deterministic. Retrieval currently uses lightweight lexical token overlap; it is
not a vector database or semantic embedding model.

## Experimental from-scratch model

LionAI includes a Llama-compatible decoder initialized from random weights and trained
on structured project-tree examples, including repository metadata and paths from licensed,
public GitHub repositories. The earlier 256-wide, 4-layer profile (about 4.7 million parameters) was only a pipeline
smoke test and did not produce reliable project-tree output. The recommended retraining
profile is width 512, 8 attention heads, 8 layers and a 512-token context (about 34 million
parameters with a 2,048-token vocabulary). CI exports F32 GGUF, quantizes it to Q4_K_M,
and checks CPU inference with llama.cpp. It also runs a blind set of
cross-domain prompts and separately measures JSON validity and directory-tree integrity.
This remains an experimental, narrowly scoped scaffold generator; successful GGUF loading
does not establish broad language competence.

- JETBRAINS_DATASET.md: dataset ingestion, provenance and license policy
- DATASET_QUALITY.md: dataset quality and evaluation boundaries
- CURATED_DATASET_V2.md: isolated task-aligned v2 corpus and retraining workflow
- SCRATCH_TRAINING.md: scratch training
- GGUF_EXPORT.md: GGUF export and runtime validation
- LM_STUDIO.md: Q4_K_M import and local validation

## Quick start (Windows)

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -U pip
    pip install -e ".[dev]"
    Copy-Item .env.example .env

## Import data, train and export

Install optional training dependencies and provide a GitHub token for repository-tree
requests. The importer downloads metadata and paths only, never source-code contents.

    pip install -e ".[training,export]"
    $env:GITHUB_TOKEN = "YOUR_GITHUB_TOKEN"
    python scripts/import_jetbrains_dataset.py
    python scripts/audit_dataset.py --json-out artifacts/dataset-audit/report.json
    python -m lionai.data_split
    python scripts/run_bpe_smoke_test.py --llama-tokenize "C:\\path\\to\\llama-tokenize.exe"

Only continue if `artifacts/bpe-smoke/bpe-smoke-report.json` reports `"passed": true`:

    python scripts/train_scratch.py --tokenizer artifacts/bpe-smoke/lionai-bpe-smoke-2048.model --epochs 10 --d-model 512 --heads 8 --layers 8 --context-size 512 --batch-size 2 --learning-rate 0.00015 --threads 4 --device cuda
    python scripts/export_gguf.py --checkpoint artifacts/scratch-model/checkpoint-best.pt --tokenizer artifacts/bpe-smoke/lionai-bpe-smoke-2048.model

CI builds llama.cpp, tests the F32 GGUF, exports and tests Q4_K_M, and stores a blind
generation report. See [LM Studio instructions](docs/LM_STUDIO.md) for importing the compact
artifact. llama.cpp runtime success validates the GGUF execution path, not full LM Studio
release compatibility or project-planning quality.

## Development

    pip install -e ".[dev]"
    pytest

## Held-out scaffold evaluation

Run a deterministic offline evaluation without starting llama.cpp or LM Studio:

    python scripts/evaluate_scaffolds.py --output artifacts/evaluation/scaffold-evaluation.json

The blind JSONL set uses prompts separate from the retrieval catalog and reports technology-profile
accuracy, required-path recall, and structural-integrity checks (duplicate paths, case-only
collisions, and file-as-parent conflicts). This currently evaluates the rule-based offline
fallback, not neural-model generation. Profile accuracy is based on the lightweight keyword
classifier; required-path recall is the more useful measure of how complete its baseline tree is.


## Learn from an existing repository

LionAI can convert a repository tree into a supervised instruction record. It accepts a local checkout or a public GitHub repository URL. The importer records relative paths, file/directory kinds and filename-extension language hints; it does **not** open source files or collect file contents. It skips common generated/vendor directories, symlinks and obvious secret/credential files, and caps each imported tree at 500 entries.

Import a local checkout:

    python scripts/import_repository.py ./path/to/repository

Import a public GitHub repository (optionally pin a branch):

    python scripts/import_repository.py https://github.com/owner/repository/tree/main

Optionally supply the task represented by the repository:

    python scripts/import_repository.py ./path/to/repository --prompt "Create a modular Python API with authentication and tests."

The default output is appended to `lionai/data/scratch/instruction_batch_repositories.jsonl`, which is discovered by the existing data-split pipeline. Re-importing the same source is rejected to avoid accidental duplicates. Rebuild the manifest and train a fresh model to apply new data:

    python -m lionai.data_split
    python scripts/train_tokenizer.py --vocab-sizes 2048 --model-types unigram
    python scripts/train_scratch.py --tokenizer artifacts/tokenizer/lionai-unigram-2048.model --epochs 10 --d-model 512 --heads 8 --layers 8 --context-size 512 --batch-size 2 --learning-rate 0.00015 --threads 4 --device cuda
    python scripts/export_gguf.py --checkpoint artifacts/scratch-model/checkpoint-best.pt --tokenizer artifacts/tokenizer/lionai-unigram-2048.model

The importer assigns a source group so examples from one repository stay together in a single data split and cannot leak across train/validation/holdout. One repository is only one training example; import many diverse, appropriately licensed repositories and evaluate on unseen repositories. The current training command starts from random initialization; it does not fine-tune or resume the previous GGUF.


## Discover up to 1,000 GitHub repositories automatically

The batch collector searches across multiple programming-language categories and accepts a repository
only when its GitHub About/description is present and its SPDX license is one of MIT, Apache-2.0,
BSD-2-Clause or BSD-3-Clause. The instruction prompt is created exactly as
`Create a {repository description}`. Repositories without an About description, without an
approved license, with an empty/invalid tree, or already present in the JSONL dataset are skipped.

The collector stores the GitHub description as the instruction and the repository's Git tree
(paths plus file/directory types) as the expected output. It does not fetch README text, source
code blobs or other file contents. Generated folders, dependency directories and obvious
credential/secret paths are filtered. Each repository is retained as a separate source group to
prevent its examples leaking between training, validation and holdout splits.

A GitHub token is required for a large collection run because GitHub limits unauthenticated API
requests. Set `GITHUB_TOKEN` (or `GH_TOKEN`) in the environment; never put the token in source
code or commit it:

    $env:GITHUB_TOKEN = "YOUR_GITHUB_TOKEN"
    python scripts/collect_github_repositories.py --limit 1000 --max-candidates 8000

The default maximum is 1,000 accepted repositories, with up to 4,000 candidates inspected.
Increase the candidate budget if many repositories lack descriptions or approved licenses:

    python scripts/collect_github_repositories.py --limit 1000 --max-candidates 8000

The output is appended to `lionai/data/scratch/instruction_batch_repositories.jsonl`.
After collection, rebuild the split manifest, train a new tokenizer and scratch model, and export
a fresh F32 GGUF using the training commands above. Collection does not itself train the model.
