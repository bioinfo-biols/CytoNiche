r"""
Extract cell features from anndata
"""
from loguru import logger


import torch
from torch_geometric.nn import knn_graph

def Spatial_KNN_Net(
        adata,
        batch_col: str = "_batch",
        k_cutoff: int = 15,
        loop: bool = False,
        n_jobs: int = 16,
    ) -> torch.Tensor:

    logger.info("Calculating spatial neighbor graph ...")

    coords = adata.obsm["spatial"]
    x = torch.tensor(coords, dtype=torch.float32)
    batch = torch.tensor(adata.obs[batch_col].values, dtype=torch.long)

    edge_index = knn_graph(
        x=x,
        batch=batch,
        k=k_cutoff,
        loop=loop,
        flow='target_to_source',
        num_workers=n_jobs
    )

    logger.info(
        f'The graph contains {edge_index.shape[1]} edges, {adata.n_obs} cells.'
    )
    logger.info(
        f'{edge_index.shape[1] / adata.n_obs} neighbors per cell on average.'
    )


    return edge_index
