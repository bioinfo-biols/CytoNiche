r"""
MNN（Mutual Nearest Neighbors）- Modified from https://github.com/gao-lab/DECIPHER/blob/main/decipher/graphic/knn.py
"""
from collections import defaultdict

import numpy as np
import pandas as pd
import anndata as ad
from sklearn.utils.extmath import randomized_svd
from sklearn.neighbors import NearestNeighbors
from loguru import logger

from tqdm import tqdm
from numba import njit, prange

from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix

import torch
try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False

def findMNN(
    x: np.ndarray,
    y: np.ndarray,
    name_x: list[str],
    name_y: list[str],
    k_mnn: int = 5,
    k_components: int = 20,
    use_faiss: bool = False,
    n_jobs: int = -1,
) -> pd.DataFrame:
    r"""
    Find mutual nearest neighbors (MNN) pairs

    Parameters
    ----------
    x:
        scaled expression of batch A (gene x cell)
    y:
        scaled expression of batch b (gene x cell)
    name_x:
        cell names of batch A
    name_y:
        cell names of batch B
    mnn_k:
        number of nearest neighbors in computing MNN
    k_components:
        SVD components
    """
    z_norm = svd(x, y, k_components)
    z_x, z_y = z_norm[: x.shape[0]], z_norm[x.shape[0] :]

    knn_a2b = compute_knn(z_x, z_y, k_mnn=k_mnn,use_faiss=use_faiss,n_jobs=n_jobs)
    knn_b2a = compute_knn(z_y, z_x, k_mnn=k_mnn,use_faiss=use_faiss,n_jobs=n_jobs)

    pairs_a2b = create_pairs(knn_a2b)
    pairs_b2a = create_pairs(knn_b2a, reverse=True)
    pairs = pairs_a2b & pairs_b2a
    pairs = np.array(list(pairs))
    mnns = pd.DataFrame(pairs, columns=["cell1", "cell2"])
    mnns["cellname1"] = mnns.cell1.apply(lambda x: name_x[x])
    mnns["cellname2"] = mnns.cell2.apply(lambda x: name_y[x])
    return mnns

def compute_knn(
    query: np.ndarray,
    data: np.ndarray,
    k_mnn: int = 10,
    use_faiss: bool = False,
    metric: str = "euclidean",
    n_jobs: int = -1,
) -> np.ndarray:
    """
    Compute k nearest neighbors indices of query among data.
    Returns array of shape (n_query, k) with neighbor indices in data.

    If query is the same object as data, it returns the nearest neighbors including self (first col=itself).
    """
    if _HAS_FAISS and use_faiss:
        # Use faiss for large-scale fast KNN (CPU or GPU depending on FAISS build)
        try:
            import faiss  # local import
            d = data.shape[1]
            index = faiss.IndexFlatL2(d)
            index.add(data.astype(np.float32))
            D, I = index.search(query.astype(np.float32), k_mnn)
            return I
        except Exception as e:
            logger.warning(f"FAISS fallback failed: {e}. Using sklearn NN.")
            # fallback to sklearn

    # sklearn fallback
    # use brute force with KDTree / BallTree via NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k_mnn, algorithm="auto", metric=metric, n_jobs=n_jobs)
    nn.fit(data)
    I = nn.kneighbors(query, return_distance=False)
    return I

def svd(x: np.ndarray, y: np.ndarray, k_components: int = 20) -> tuple[np.ndarray]:
    r"""
    Fast SVD

    Parameters
    ----------
    x:
        scaled expression of batch A (gene x cell)
    y:
        scaled expression of batch b (gene x cell)
    k_components:
        number of components to keep

    Returns
    ----------
    z_norm:
        normalized embedding
    """
    if x.shape[0] > 1_000_000 or y.shape[0] > 1_000_000:
        from harmony import harmonize

        # batch
        batch = [0] * x.shape[0] + [1] * y.shape[0]
        batch = pd.DataFrame(batch, columns=["batch"])
        # pca
        z = np.vstack([x, y])
        z, _, _ = randomized_svd(z, n_components=k_components, random_state=0)
        # harmonize
        z_norm = harmonize(z, batch, "batch", use_gpu=True)
        return z_norm

    try:
        dot = torch.from_numpy(x).cuda().half() @ torch.from_numpy(y).T.cuda().half()
        dot = dot.cpu().float().numpy()
    except:  # noqa
        dot = torch.from_numpy(x) @ torch.from_numpy(y).T
        dot = dot.numpy()
    torch.cuda.empty_cache()
    u, s, vh = randomized_svd(dot, n_components=k_components, random_state=0)
    z = np.vstack([u, vh.T])  # gene x k_components
    z = z @ np.sqrt(np.diag(s))  # will reduce the MNN pairs number greatly
    z_norm = l2_norm(z)  # follow Seurat
    return z_norm
def l2_norm(mat: np.ndarray, axis: int = 1, eps: float = 1e-12) -> np.ndarray:
    """L2 normalize rows (axis=1) or columns (axis=0)."""
    if axis == 1:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
    else:
        norms = np.linalg.norm(mat, axis=0, keepdims=True)
    norms = np.maximum(norms, eps)
    return mat / norms

def cal_mnn(
    adata: ad.AnnData,
    batch_col: str = "_batch",
    n_pcs: int = 50,
    k_mnn: int = 5,
    ref_based: bool = False,
    ref_batch: int = None,
    use_faiss: bool = False,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Main function: compute MNN pairs for an AnnData object.

    Returns a DataFrame with global indices (cell global index in adata.obs) as 'cell1' and 'cell2',
    and names (obs_names) for convenience.
    """
    if batch_col not in adata.obs.columns:
        raise KeyError(f"_batch column '{batch_col}' not found in adata.obs")

    batch = adata.obs[batch_col]

    if isinstance(adata.X, csc_matrix) or isinstance(adata.X, csr_matrix):
        x = adata.X.todense().copy()
    else:
        x = adata.X.copy()

    n_cell = x.shape[0]
    cell_names = np.array([f"batch_{b}_{idx}" for idx, b in enumerate(batch)])
    name2idx = dict(zip(cell_names, range(n_cell)))

    # get MNN pairs
    logger.info(f"Computing MNN pairs with k = {k_mnn}")
    batches, cells_per_batch = np.unique(batch, return_counts=True)
    n_batch = len(batches)

    all_mnn_pairs = []
    if ref_based:
        # ref batch is batch with most cells
        logger.debug("Use reference-based MNN")
        if ref_batch is not None:
            ref_batch_idx = batch == ref_batch
        else:
            ref_batch = batches[np.argmax(cells_per_batch)]
            ref_batch_idx = batch == ref_batch
        X_i, name_i = x[ref_batch_idx], cell_names[ref_batch_idx]
        for batch_j in tqdm(batches,desc="Processing reference-based MNN pairs"):
            if batch_j == ref_batch:
                continue
            batch_j_idx = batch == batch_j
            X_j, name_j = x[batch_j_idx], cell_names[batch_j_idx]
            mnn_pairs = findMNN(X_i, X_j, name_i, name_j, k_mnn, n_pcs,use_faiss,n_jobs)
            all_mnn_pairs.append(mnn_pairs)
    else:
        for i, batch_i in enumerate(tqdm(batches,desc="Processing MNN pairs")):
            batch_i_idx = batch == batch_i
            X_i, name_i = x[batch_i_idx], cell_names[batch_i_idx]
            for j in range(i + 1, n_batch):
                batch_j_idx = batch == batches[j]
                X_j, name_j = x[batch_j_idx], cell_names[batch_j_idx]
                mnn_pairs = findMNN(X_i, X_j, name_i, name_j, k_mnn, n_pcs,use_faiss,n_jobs)
                all_mnn_pairs.append(mnn_pairs)
    pairs = pd.concat(all_mnn_pairs)
    # convert to global cell index
    pairs["cell1"] = pairs["cellname1"].apply(lambda x: name2idx[x])
    pairs["cell2"] = pairs["cellname2"].apply(lambda x: name2idx[x])
    pairs = pairs[["cell1", "cell2"]].values
    pairs = np.unique(pairs, axis=0)

    # get MNN dict
    mnn_dict = defaultdict(list)
    for r, c in pairs:
        mnn_dict[r].append(c)
        mnn_dict[c].append(r)

    # exclude cells without MNN
    mnn_cell_idx = np.unique(pairs.ravel())
    return mnn_dict, mnn_cell_idx
@njit
def create_pairs(knn_result: np.ndarray, reverse=False) -> tuple:
    r"""
    Create MNN pairs

    Parameters
    ----------
    knn_result:
        knn results
    reverse:
        reverse the pairs
    """
    num_rows = knn_result.shape[0]
    pairs = set()
    for i in prange(num_rows):
        for j in knn_result[i]:
            if reverse:
                pairs.add((j, i))
            else:
                pairs.add((i, j))
    return pairs
