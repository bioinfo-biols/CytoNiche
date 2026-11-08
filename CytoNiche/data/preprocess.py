r"""
Extract cell features from anndata
"""
import time
from typing import Optional
import scanpy as sc
import numpy as np
from anndata import AnnData


from sklearn.preprocessing import LabelEncoder
from loguru import logger
#ref : https://github.com/gao-lab/DECIPHER/blob/main/decipher/data/process.py
def anndata_process(adata_raw:list[AnnData] | AnnData,
                        ignore_batch:Optional[bool]=False,
                        join:Optional[str]="inner",
                        min_genes:Optional[int]=30,
                        min_cells:Optional[int]=10,
                        call_hvg:Optional[int]=2000,
                        scale:Optional[bool]=False,
    )-> tuple[AnnData, np.ndarray | None]:
    r"""
    Scanpy workflow using Seurat HVG

    Parameters
    ----------
    adata_raw
        AnnData or list of AnnData
    ignore_batch
        whether to ignore batch
    min_gene
        min number of genes per cell
    min_cell
        min number of cells per gene
    call_hvg
        n top genes

    Return
    ----------
    anndata object
    """

    batch_idx = None
    if isinstance(adata_raw, AnnData):
        if 'batch' in adata_raw.obs.columns:
            batch_idx = LabelEncoder().fit_transform(adata_raw.obs['batch'])
        adata = adata_raw.copy()
    else:
        adata= sc.concat(adata_raw,join=join,uns_merge='same')
        batch_idx = LabelEncoder().fit_transform(adata.obs["batch"])

    del adata_raw

    if 'counts' not in adata.layers.keys():
        adata.layers["counts"] = adata.X.copy()

    if batch_idx is not None and not ignore_batch:
        logger.info(f"Detected {np.unique(batch_idx).shape[0]} batches.")
        adata.obs["_batch"] = batch_idx


    logger.info(f"Preprocessing {adata.n_obs} cells.")
    start_time = time.time()

    cell_num, gene_num = adata.X.shape
    if min_genes > 0:
        sc.pp.filter_cells(adata, min_genes=min_genes)
        logger.info(f"Filter {cell_num - adata.n_obs} cells with < {min_genes} genes.")
    if min_cells > 0:
        sc.pp.filter_genes(adata, min_cells=min_cells)
        logger.info(f"Filter {gene_num - adata.n_vars} genes with < {min_cells} cells.")

    adata.layers["counts"] = adata.X.copy()

    # data normalization
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata  # keep full dimension safe


    if call_hvg > 0:
        if call_hvg >= adata.n_vars:
            adata.var["highly_variable"] = True
            logger.info(f"hvg:{call_hvg} >= n_vars:{adata.n_vars}, set all genes as HVGs.")
        else:
            logger.info(f"Selecting {call_hvg} highly variable genes.")
            sc.pp.highly_variable_genes(
                adata,
                layer="counts",
                n_top_genes=call_hvg,
                subset=True,
                flavor="seurat_v3",
                batch_key="batch" if "batch" in adata.obs.columns else None,
            )

    if scale:
        sc.pp.scale(adata, max_value=10)

    logger.success(f"Preprocessing finished in {time.time() - start_time:.2f} seconds.")
    return adata

def permutation(feature):
    ids = np.arange(feature.shape[0])
    ids = np.random.permutation(ids)
    feature_permutated = feature[ids]

    return feature_permutated
