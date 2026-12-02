# GGUF F32 export and runtime validation

## Build and export

The tokenizer parity workflow trains an experimental SentencePiece BPE tokenizer from the training split,
exports a tiny random-weight GGUF, and compares exact token IDs with llama.cpp. The exporter
must write `tokenizer.ggml.add_space_prefix=false` to match SentencePiece
`add_dummy_prefix=false`; omitting this metadata causes llama.cpp to insert an extra
`▁` token after control markers and shifts all following token IDs.

Only after the parity workflow passes should the manual scratch-training workflow train the
Transformer from random initialization using that exact tokenizer and export the F32 GGUF.

## Automated llama.cpp validation

The workflow builds the CPU tools from the current upstream `ggml-org/llama.cpp`
source and invokes `llama-cli` directly on the original **F32 GGUF** with CPU-only inference
(`--threads 2`). No quantization or alternate GGUF is produced. The job fails if compilation,
model loading, or token generation fails. The uploaded artifact contains the unchanged F32
GGUF, runtime log and a machine-readable runtime report.

The tokenizer smoke test is separate from model training and does not establish model quality.
The manual training workflow uses the 512-wide, 8-layer configuration and blocks before
training if tokenizer parity fails. Successful loading proves that the tested GGUF can be
consumed by the tested llama.cpp revision; it does not prove useful language capability or
guarantee compatibility with every LM Studio release.

## Download the artifact

Open the [LionAI Actions workflow](https://github.com/AngmarX-dev/LionAI/actions/workflows/scratch-training.yml?query=branch%3Arebuild%2Flionai-gguf-cpu),
select the latest successful run on `rebuild/lionai-gguf-cpu`, then download
`lionai-scratch-gguf-f32-runtime-tested` under **Artifacts**.

## Run locally with llama.cpp on Windows

After extracting the artifact and obtaining a Windows CPU build of llama.cpp:

```powershell
.\llama-cli.exe -m .\lionai-scratch-f32.gguf -p "Create a small Python project structure." -n 32 -t 4
```

Use a small thread count first; adjust `-t` based on measured throughput and system load.

## Import into LM Studio

1. Open LM Studio and use **My Models** to add the directory containing the GGUF file to its model search paths.
2. Refresh the model list and select `lionai-scratch-f32`.
3. Load it using CPU inference; keep context length modest (the CI model context is 64 tokens).
4. If LM Studio rejects the model, capture the loader log and compare its llama.cpp version with the runtime-tested revision.

LM Studio uses its own bundled llama.cpp build and may differ from the revision used in CI.

## Important limitations

- The tiny random-initialized scratch model is a pipeline-validation artifact, not a general-purpose
  assistant and not a production-ready project generator.
- The automated CI validates F32 GGUF loading and a short CPU generation. LM Studio
  GUI import remains a separate local check.


## Experimental BPE tokenizer compatibility gate

Do not start a full retraining run merely to test tokenizer compatibility. The isolated
smoke test below trains a SentencePiece BPE tokenizer from the existing training split,
exports a tiny one-layer random-weight GGUF using that exact tokenizer, and compares
SentencePiece token IDs with the IDs emitted by `llama-tokenize`.

The test uses NFKC pre-normalization, SentencePiece identity normalization,
`add_dummy_prefix=false`, byte fallback, and the existing user-defined control markers.
It does not modify the production Transformer configuration, dataset, or checkpoint.

Install the training/export dependencies, then run from the repository root:

```powershell
pip install -e ".[training,export]"
python scripts/run_bpe_smoke_test.py `
  --llama-tokenize "C:\path\to\llama-tokenize.exe"
```

The script writes its experimental tokenizer, tiny GGUF, exact token-ID comparison and
summary report under `artifacts/bpe-smoke/`. It exits non-zero if any comparison prompt
has a token-ID mismatch. The current comparison set includes English, Persian, mixed
paths/code and JSON punctuation.

**Proceed to full training only when every diagnostic and language prompt reports `exact_match: true`.**
A pass establishes tokenizer parity for this test set and GGUF loadability with the
tested llama.cpp binary; it does not establish Transformer/logits parity or model quality.
The tiny smoke GGUF is not the final LionAI model.
