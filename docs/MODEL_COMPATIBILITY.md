# GGUF model compatibility

GGUF is a serialization/container format used by llama.cpp-family runtimes. It does not make every neural-network architecture executable by every GGUF runtime. A model must use an architecture implemented by the exact llama.cpp/LM Studio build.

LionAI deliberately integrates through the local OpenAI-compatible HTTP API. This avoids coupling the project planner to a particular GGUF architecture and permits switching models without changing the application.

Suggested baseline for CPU experiments: a small instruction-tuned model in Q4_K_M, 2K–4K context, and a thread count near the number of physical CPU cores. Benchmark several prompts on the target machine before selecting a default. A tiny model trained from random initialization will not provide general software-architecture knowledge without a very large, carefully curated training corpus and substantial compute.
