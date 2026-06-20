# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

A hands-on LangChain course — each script demonstrates one LangChain concept in isolation (LLM invocation, document loaders, etc.). Built for learning and easy to follow for beginners.

## Essential commands

```bash
uv run main.py                # Run LLM version-check and invocation demo
uv run document_loaders.py    # Run document loader demo (currently PDF)
uv add <package>              # Add a new dependency
uv sync                       # Sync dependencies after manual edits
```

## Environment setup

Copy `.env.example` if it exists (or create `.env`) with:

```
OPENAI_API_KEY=your_key
DEEPSEEK_API_KEY=your_key
```

## Architecture

- **`docs/`** — Sample files (PDF, etc.) used as input for document loaders.

## Commit conventions

- Follow **Conventional Commits** (`feat:`, `chore:`, `refactor:`, `fix:`, etc.)
- Commit messages must describe in detail:
  - **What was installed** — any new dependencies and their purpose
  - **What was added/changed** — new functions, files, or modifications
  - **What functions do** — what each new function demonstrates
  - **What functions use and why** — dependencies each function relies on, and the reasoning behind key parameters (e.g., `search_type="similarity"` for cosine semantic matching, `chunk_overlap=50` to prevent sentence cutoff at chunk boundaries)
  - **What they show** — what output the user should expect
- Keep commits small and digestible — one logical change per commit.

## Code style

- Verify imports actually exist before writing them (e.g., `ChatDeepSeek` not `ChatDeepseek`)
- Remove unused imports before committing
- Always use `with tempfile.TemporaryDirectory() as tmpdir:` for Chroma vector
  stores — pass `persist_directory=tmpdir` to `Chroma.from_documents()` so each
  run starts fresh (no duplicate documents) and the temp dir is auto-cleaned on exit.
  Never let Chroma write to its default persist directory.
