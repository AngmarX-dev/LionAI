# GitHub repository dataset collection

Run `python scripts/collect_github_repositories.py --limit 1000` with
`GITHUB_TOKEN` set in the environment.

## Acceptance rules

- A non-empty GitHub repository description (the About field) is mandatory.
- The instruction is `Create a ` followed by the description, unchanged.
- Only repositories with SPDX license MIT, Apache-2.0, BSD-2-Clause or BSD-3-Clause are accepted.
- Public, non-archived, non-fork repositories are discovered across multiple languages.
- Up to 500 paths are retained per repository by default.
- Source blobs, README content and file contents are never downloaded.
- Common dependency/build folders and obvious secrets/credentials are excluded.
- Duplicate repository records are skipped.

## API limits

GitHub Search exposes at most 1,000 results per query. The collector searches several language
queries and deduplicates results across them. A token is required for a practical 1,000-repository
run. GitHub may still return fewer than the requested number if the candidate budget is exhausted,
licenses are unavailable/unapproved, repositories have no About text, or tree requests fail.
Use `--max-candidates` to increase the number of repositories inspected.

## Training

The output JSONL uses LionAI's existing instruction-record schema and is automatically discovered
by `python -m lionai.data_split`. Run the tokenizer training, scratch training and F32 GGUF export
steps in the root README after collection. A larger dataset is not a guarantee of model quality;
evaluate on held-out repositories before treating the model as usable.
