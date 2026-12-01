# GGUF F32 export and runtime validation

## Build and export

The scratch-training workflow builds a tiny decoder from random initialization, trains its
SentencePiece Unigram tokenizer on the training split, and exports an F32 GGUF container.

## Automated llama.cpp validation

The workflow builds the CPU tools from the current upstream `ggml-org/llama.cpp`
source and invokes `llama-cli` directly on the original **F32 GGUF** with CPU-only inference
(`--threads 2`). No quantization or alternate GGUF is produced. The job fails if compilation,
model loading, or token generation fails. The uploaded artifact contains the unchanged F32
GGUF, runtime log and a machine-readable runtime report.

This is a runtime smoke test, not a quality benchmark. The model is deliberately tiny
(512-token vocabulary, 64-dimensional width, two decoder blocks in CI) and trained for one
epoch. Successful loading proves that this particular GGUF can be consumed by the tested
llama.cpp revision; it does not prove useful language capability or guarantee compatibility
with every LM Studio release.

## Download the artifact

Open the [LionAI Actions workflow](https://github.com/AngmarX-dev/LionAI/actions/workflows/scratch-training.yml?query=branch%3Arebuild%2Flionai-gguf-cpu),
select the latest successful run on `rebuild/lionai-gguf-cpu`, then download
`lionai-scratch-gguf-f32-runtime-tested` under **Artifacts**.

## Run locally with llama.cpp on Windows

After extracting the artifact and obtaining a Windows CPU build of llama.cpp:

```powershell
.\llama-cli.exe -m .\lionai-scratch-q4_k_m.gguf -p "Create a small Python project structure." -n 32 -t 4
```

Use a small thread count first; adjust `-t` based on measured throughput and system load.

## Import into LM Studio

1. Open LM Studio and use **My Models** to add the directory containing the GGUF file to its model search paths.
2. Refresh the model list and select `lionai-scratch-f32`.
3. Load it using CPU inference; keep context length modest (the CI model context is 64 tokens).
4. If LM Studio rejects the model, capture the loader log and compare its llama.cpp version with the runtime-tested revision.

LM Studio uses its own bundled llama.cpp build and may differ from the revision used in CI.

## Important limitations

- Q4_K_M reduces storage and memory requirements; it cannot add knowledge or improve training.
- The tiny random-initialized scratch model is a pipeline-validation artifact, not a general-purpose
  assistant and not a production-ready project generator.
- The automated CI validates F32 GGUF loading and a short CPU generation. LM Studio
  GUI import remains a separate local check.
