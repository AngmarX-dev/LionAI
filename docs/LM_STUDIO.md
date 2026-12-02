# LM Studio: LionAI Q4_K_M

The CI pipeline exports two artifacts:

- `lionai-scratch-f32.gguf`: reference, unquantized model.
- `lionai-scratch-Q4_K_M.gguf`: compact CPU-oriented quantized model.

## Load in LM Studio

1. Download `lionai-scratch-Q4_K_M.gguf` from the successful GitHub Actions run artifact.
2. In LM Studio, open **My Models** and import the GGUF file (or place it in the configured local model directory).
3. Load the model with a context length of **512**. Do not configure a larger context than the model metadata reports.
4. Select CPU inference. On systems with limited RAM, keep the GPU offload at zero or low.
5. Use the prompt template below. If the selected LM Studio release does not automatically recognize the special tokens, configure the Llama-compatible chat template manually.

## Prompt template

```text
<|user|>
Create a project scaffold for: [describe the application, platform, technologies and required features].
Return JSON only with exactly these top-level keys:
project_name, summary, files.
Each files item must contain exactly path and kind, where kind is file or directory.
Use relative POSIX paths, list every parent directory explicitly, and create empty file placeholders only.
<|assistant|>
```

## Validation boundary

The GitHub workflow verifies that the Q4_K_M GGUF loads and generates tokens through the same llama.cpp runtime family used by LM Studio. This is a strong format/runtime compatibility check, but it is **not** a direct test of every LM Studio release. Import the artifact in the installed LM Studio version to complete that final application-level check.

The blind evaluation report is also attached to the workflow artifacts. JSON syntax and directory-tree integrity are measured separately; a syntactically valid response is not automatically considered a correct or useful project layout.
