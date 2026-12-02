# LM Studio and llama.cpp: LionAI GGUF

LionAI is intended to produce project-tree JSON, not conversational prose.

## Load the model

1. Load the GGUF in LM Studio or start a llama.cpp server with the model.
2. Keep the context length within the model's trained context limit.
3. CPU inference is supported. GPU offload is optional.
4. Configure the model's chat template to recognize `<|user|>` and `<|assistant|>` if required by the exported tokenizer.

## Structured generation

The LionAI client sends a strict `response_format` JSON Schema request to the OpenAI-compatible `/v1/chat/completions` endpoint. Current compatible servers can convert the schema into a grammar and constrain decoding to the required object shape:

- exactly `project_name`, `summary`, and `files` at the root;
- each file entry contains exactly `path` and `kind`;
- `kind` is either `file` or `directory`;
- the file count is bounded by `LIONAI_MAX_FILES`.

If the server does not support JSON Schema mode, LionAI retries with JSON-object mode. Very old servers may use plain completion as a last compatibility fallback. Every response is still parsed and validated locally; invalid model output is rejected and the planner uses its offline fallback.

Structured decoding does not mean the Transformer stops generating tokens. It means the runtime restricts which next tokens are legal, so the model cannot freely drift into explanations or malformed JSON when grammar mode is active.

## Validation boundary

JSON Schema constrains the output shape, while LionAI's Pydantic and tree validators check additional rules such as Windows-safe paths, duplicate names, explicit parent directories, and file/directory conflicts. GGUF loading alone does not establish that the model has learned to design good project architectures.
