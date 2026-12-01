# Planning engine

LionAI separates domain detection from model inference.

- The local GGUF model receives a technology-aware architecture brief and returns a JSON project plan.
- A small profile detector supplies a domain hint; explicit user requirements always take priority.
- If inference is unavailable, profile-specific starter trees keep the CLI usable for common stacks.
- Pydantic validates every plan before the filesystem layer receives it.
- `lionai --dry-run "..." ` prints the proposal without creating or modifying files.

Profiles are intentionally lightweight Python constants. They add negligible runtime overhead and do not require a second ML model.

## Current profile coverage

Python, TypeScript/JavaScript web, Rust, Go, Java, PHP, C/C++, .NET, mobile, data/ML, and a technology-neutral fallback. The online model remains responsible for detailed, mixed-stack and less common architectures.
