# LionAI — English-First Clean Rebuild

## Objective
Build a compact, CPU-friendly, independently trained model that understands **English software requirements** and selects a project file/folder structure. Version 1 is English-only at the natural-language input and evaluation layers. It does not generate source-code contents. A deterministic composer validates and serializes selected paths as JSON. Project naming is handled separately from the path-selection model.

The repository corpus remains programming-language-agnostic: source-code paths and file extensions from all supported ecosystems are retained as structural evidence. “English-only” means English requirement prompts, tokenizer text, curated supervision, and language-specific evaluation—not restricting projects to English-language programming ecosystems.

Target runtime goals: small quantized model, CPU-first inference, and later evaluation of GGUF compatibility with llama.cpp and LM Studio. GGUF compatibility is an engineering gate, not assumed for an arbitrary encoder architecture.

## Raw repository corpus
The directory datasets/raw_data_per_repository/<year>/<owner>_<repository>.csv contains headerless two-column CSV files: relative_path,kind, where kind is normally f (file) or d (directory). It records repository trees, not source contents or natural-language requirements.

### How LionAI uses it
Run:
python scripts/prepare_repository_corpus.py --raw-dir datasets/raw_data_per_repository --output-dir artifacts/repository-structural

The pipeline validates and normalizes relative paths, rejects traversal/absolute paths, restores missing parent directories, filters common dependency/generated subtrees, extracts repository trees and parent-child path edges, builds extension/component vocabularies, infers conservative programming-language signals, and groups yearly snapshots by repository filename stem to prevent split leakage.

This is weak structural supervision. It can teach path hierarchy, naming patterns, file-vs-directory distinctions, and repository-level structural priors. It cannot teach how an English user requirement maps to a suitable architecture by itself. That mapping requires a separate curated English requirement-to-tree dataset.

### Output files
- repository_trees.jsonl.gz: one normalized tree per repository snapshot, with split and weak language signals.
- path_edges.jsonl.gz: parent/child structural examples for learning hierarchy and path composition priors.
- path_vocabulary.json: component, extension, and entry-kind statistics.
- dataset_report.json: counts, split distribution, rejected records, and limitations.

GitHub Actions workflow: .github/workflows/prepare-repository-corpus.yml. It runs tests, processes the raw corpus, and uploads lionai-repository-structural-dataset as an artifact.

## Weak architecture profiles

Build weak multi-label architecture profiles from the normalized repository trees:

```bash
python scripts/build_architecture_profiles.py \
  --trees artifacts/repository-structural/repository_trees.jsonl.gz \
  --output-dir artifacts/architecture-profiles
```

This produces:
- `architecture_profiles.jsonl.gz`: one profile per repository snapshot, preserving the original repository-family split.
- `architecture_profile_report.json`: feature and language-signal counts.

The profile extractor records evidence for broad structural features such as frontend, backend, API, database, authentication, testing, mobile, data science, infrastructure, documentation, CLI, and monorepo. Labels are deliberately weak: they are inferred from path names, filenames, and extensions, and are accompanied by evidence. They are not ground-truth claims that a capability works. The extractor does not fabricate English requirement descriptions.

The training workflow now builds and uploads these profiles alongside the structural checkpoint. The next supervised stage must pair English requirements with reviewed project trees; profiles alone do not create that mapping.

## Version 1 language policy
- Requirement input language: English only.
- Curated requirement-to-tree examples: English only.
- Tokenizer training text: English requirement text plus path/name tokens; no Persian corpus.
- Evaluation prompts and benchmark: English only.
- Repository path structures and programming-language ecosystems: retain all valid examples; do not filter out Python, JavaScript, Java, Rust, C/C++, Go, PHP, Ruby, and other ecosystems.
- Keep language handling modular so additional natural languages can be introduced later without changing the path composer or structural representation.

## Model design constraints
- Train from scratch; no pretrained language model dependency.
- Encoder-only path/feature selection; no autoregressive text generation and no summary head.
- Use this corpus for structural pretraining/priors only.
- Use curated English requirement-to-tree examples for supervised requirement understanding.
- Group splits by repository family and project archetype to prevent leakage.
- Evaluate path precision/recall/F1, required-path recall, extra-path rate, parent completeness, tree validity, CPU latency, and RAM before training or export.
- Do not claim GGUF/llama.cpp/LM Studio support until an actual converted model loads and produces verified outputs in those runtimes.

## Development target
Windows 11, Intel Core i5-12450HX, 24 GB RAM, NVIDIA RTX 4050 Laptop GPU (6 GB VRAM). CPU performance is the primary optimization target.
