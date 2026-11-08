# Snapshot validation — 2026-11-09

The CytoNiche/ Python files are byte-for-byte copies of the current cleaned source.
No packaging-only algorithm fixes or changes were applied. SHA256SUMS.txt records
the file hashes. The example wrapper does not alter the original workflow.

Completed: Python syntax checks, TOML parsing, source equality checks and archive
content/integrity checks. The same cleaned source previously passed all four GAT
regression tests in the existing py310_GTN environment. That environment emitted
NumPy/PyTorch and torch-scatter/torch-sparse binary compatibility warnings.

Not completed: clean-environment dependency installation, end-to-end biological
training, GPU/CPU portability, manuscript-result reproduction, and license review.
These remaining checks should be completed before tagging a validated release.
