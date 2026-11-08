r"""
Mutual nearest neighbor (MNN) torch dataset
"""

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class MNNDataset(Dataset):
    r"""
    Mutual nearest neighbors (MNNs) dataset to provide positive samples

    Parameters
    ----------
    X:
        scaled single cell expression matrix (cell x gene)
    valid_cellidx:
        valid cell index (cells included in MNN pairs)
    mnn_dict:
        MNN pairs dict
    """

    def __init__(self, x: np.ndarray, valid_cellidx: np.ndarray, mnn_dict: dict, device):
        super().__init__()
        self.x = torch.from_numpy(x).to(device)
        self.valid_cellidx = valid_cellidx
        self.mnn_dict = mnn_dict

    def __len__(self) -> int:
        return len(self.valid_cellidx)

    def __getitem__(self, idx: int) -> tuple[Tensor]:
        idx = self.valid_cellidx[idx]
        x1 = self.x[idx]
        x2 = self.x[np.random.choice(self.mnn_dict[idx])]
        return x1, x2


class NicheDataset(Dataset):
    def __init__(self, x, x_a, neighbor_list, device):
        super().__init__()
        self.x = torch.from_numpy(x).to(device)
        self.x_a = torch.from_numpy(x_a).to(device)
        self.neighbor_list = neighbor_list
        self.device = device

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        nbr_idx = self.neighbor_list[idx]            # 直接 O(1) 取邻居列表
        nbr_idx = torch.tensor(nbr_idx, device=self.device)

        x_c = self.x[idx]
        x_n = self.x[nbr_idx]
        x_n_a = self.x_a[nbr_idx]
        return x_c, x_n, x_n_a
