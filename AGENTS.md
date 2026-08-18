# Swin-UMamba Research Development Rules

## Repository Role

This repository contains the Student-side research pipeline, including:

- MIM-adapted encoder usage
- Student training
- inference
- 2D evaluation
- 3D evaluation

The upstream Teacher and pseudo-label generation pipeline is maintained
separately in `MedSAM-research`.

## Git Policy

- Never develop directly on `main`.
- Never develop directly on `clean-paper-v1`.
- New research development must use `exp/*` branches.
- Do not rewrite historical commits.
- Do not move or recreate formal/release tags.

## Frozen Research Protocol

Do not rerun fixed MIM adaptation unless explicitly requested.

Do not silently change existing Baseline, Idea1, or Upper protocol semantics.

Do not overwrite historical experiment outputs.

## Development Policy

New methods should use explicit configuration or protocol names.

Experimental outputs should use dedicated versioned experiment directories.

Training and evaluation interfaces should remain reproducible.

## Validation

Before proposing a commit:

1. Show `git status`.
2. Show `git diff --stat`.
3. Run Python syntax checks for modified pipeline files.
4. Run relevant CLI or smoke tests.
5. Summarize protocol-impacting changes.

Do not commit or push unless explicitly requested.