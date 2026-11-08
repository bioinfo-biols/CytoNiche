# CytoNiche

CytoNiche learns expression-neighborhood relationships from single-cell-resolution
spatial references and generates complementary cell identity and predicted niche
embeddings for dissociated single-cell transcriptomes. Query inference requires
gene expression alone. Predicted niches do not directly reconstruct physical
positions or identify observed neighbors of query cells.

## Installation

Use a dedicated Python environment (Python >=3.10). Install PyTorch appropriate
for your hardware, then install the package from this repository:

```bash
python -m pip install -e .
```

Spatial graph construction uses PyG's `knn_graph` and requires **torch-cluster**.
Install its binary wheel matching the installed PyTorch/CUDA versions; it is not
installed automatically by the base configuration. Refer to the official PyG
installation guide:
https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

Optional FAISS acceleration: `python -m pip install -e ".[faiss]"`.
The MNN branch for batches exceeding one million cells additionally requires
`python -m pip install -e ".[large-data]"` and requests GPU execution.
There is no R or mclust dependency. Dependency versions are not yet pinned to a
fully validated release environment; see VALIDATION.md.

## Input data

The included research example expects these files, relative to the repository root:

```text
data/sc_data.h5ad
data/st_data.h5ad
```

Requirements:

- `.X`: raw, nonnegative expression counts before normalization and log transform.
- `.var_names`: unique, consistent gene identifiers across the two modalities.
- `.obs['batch']`: nonmissing batch IDs. Use globally distinct IDs; every separate
  spatial section must have its own batch ID so neighborhoods cannot cross sections.
- `.obs['data_type']`: `SC` for query cells and `ST` for spatial reference cells.
- Globally unique cell identifiers across both files.
- Spatial reference `.obsm['spatial']`: finite numerical coordinates in cell order.
- Each spatial section must contain more than K cells after filtering (example K=8).

The preprocessing routine selects shared genes, filters cells/genes, normalizes
to 10,000 counts per cell, applies log1p and selects highly variable genes.
The spatial reference is sorted by batch before graph construction in the example.

## Run the example

After installation, from the repository root:

```bash
python examples/run_example.py
```

The original example is retained in `CytoNiche/example.py`. Edit its paths and
hyperparameters for your dataset. It trains Cyto first, then initializes Niche
from the Cyto checkpoint and trains Niche on the spatial reference. Example
hyperparameters are illustrative and are not asserted to reproduce every paper result.

The example writes checkpoints to `cyto/` and `niche/`, and saves
`data/adata_CytoNiche.h5ad` containing both input datasets:

| Output | Meaning |
| --- | --- |
| `obsm['X_cyto']` | Retained Cyto cell identity embedding |
| `obsm['X_niche']` | Predicted niche embedding |
| `layers['X_cyto']` | Reconstructed expression on the processed scale |

Select cells by `obs['data_type'] == 'SC'` for query-only results.
The first output from `stNiche_GAT.infer()` is the spatially trained encoder output,
not the retained Cyto identity embedding. Gene order and preprocessing must match
training for any subsequent query. Save the processed gene list with your models.

## Implementation

```text
CytoNiche/data/    preprocessing and paired training datasets
CytoNiche/graph/   MNN matching and within-section spatial graphs
CytoNiche/model/   networks, losses, training and inference
CytoNiche/utils.py checkpoint persistence
examples/         runnable entry point for the research example
tests/            GAT cache and graph-independence regression checks
```

Historical class names are preserved for compatibility. Despite its name, `scVAE`
is a deterministic autoencoder in this implementation.

## Current limitations

- The example is intended for sufficiently large datasets and has not been
  validated end-to-end in this packaged environment. Inference and training can
  materialize dense matrices on the selected device; plan for sufficient RAM/VRAM.
- BatchNorm requires training batches of at least two cells, including the final
  mini-batch. The example does not automatically handle singleton final batches.
- Existing work directories are loaded with `recover=True`; use fresh directories
  for different data/configurations. This does not resume optimizer state.
- Existing model loading does not explicitly map CUDA checkpoints to CPU.
- The example executes training if imported; run it as a script rather than
  importing `CytoNiche.example` in application code.
- Do not load untrusted checkpoint/pickle files.

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

See VALIDATION.md for the checks actually performed. No biological data, pretrained
weights or manuscript files are included.

## Attribution and licensing

Some preprocessing and MNN utilities are adapted from DECIPHER; see
THIRD_PARTY_NOTICES.md. A project license has not yet been selected. This archive
does not grant an open-source license, and upstream notices must be finalized
before public distribution. Do not invent manuscript citation metadata; add the
published citation or preprint when available.
