# LionAI — Clean Rebuild

## Objective
Build a compact, CPU-friendly, independently trained model that understands Persian and English software requirements and selects a project file/folder structure. It must not generate source-code contents. A deterministic composer validates and serializes selected paths as JSON. Project naming is handled separately from the path-selection model.

Target runtime goals: small quantized model, CPU-first inference, and later evaluation of GGUF compatibility with llama.cpp and LM Studio. GGUF compatibility is an engineering gate, not assumed for an arbitrary encoder architecture.

## Raw repository corpus
The directory datasets/raw_data_per_repository/<year>/<owner>_<repository>.csv contains headerless two-column CSV files: relative_path,kind, where kind is normally f (file) or d (directory). It records repository trees, not source contents or natural-language requirements.

### How LionAI uses it
Run:
python scripts/prepare_repository_corpus.py --raw-dir datasets/raw_data_per_repository --output-dir artifacts/repository-structural

The pipeline validates and normalizes relative paths, rejects traversal/absolute paths, restores missing parent directories, filters common dependency/generated subtrees, extracts repository trees and parent-child path edges, builds extension/component vocabularies, infers conservative language signals, and groups yearly snapshots by repository filename stem to prevent split leakage.

This is weak structural supervision. It can teach path hierarchy, naming patterns, file-vs-directory distinctions, and repository-level structural priors. It cannot teach how a Persian/English user requirement maps to a suitable architecture by itself. That mapping requires a separate curated requirement-to-tree dataset.

### Output files
- repository_trees.jsonl.gz: one normalized tree per repository snapshot, with split and weak language signals.
- path_edges.jsonl.gz: parent/child structural examples for learning hierarchy and path composition priors.
- path_vocabulary.json: component, extension, and entry-kind statistics.
- dataset_report.json: counts, split distribution, rejected records, and limitations.

GitHub Actions workflow: .github/workflows/prepare-repository-corpus.yml. It runs tests, processes the raw corpus, and uploads lionai-repository-structural-dataset as an artifact.

## Model design constraints
- Train from scratch; no pretrained language model dependency.
- Encoder-only path/feature selection; no autoregressive text generation and no summary head.
- Use this corpus for structural pretraining/priors only.
- Use curated bilingual requirement-to-tree examples for supervised requirement understanding.
- Group splits by repository family and project archetype to prevent leakage.
- Evaluate path precision/recall/F1, required-path recall, extra-path rate, parent completeness, tree validity, CPU latency, and RAM before training or export.
- Do not claim GGUF/llama.cpp/LM Studio support until an actual converted model loads and produces verified outputs in those runtimes.

## Development target
Windows 11, Intel Core i5-12450HX, 24 GB RAM, NVIDIA RTX 4050 Laptop GPU (6 GB VRAM). CPU performance is the primary optimization target.
