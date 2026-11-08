import os
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data import Subset
import time
from tqdm import trange
from pathlib import Path
import numpy as np
from anndata import AnnData
from typing import Optional
from loguru import logger
import pickle
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
from copy import deepcopy
from sklearn.model_selection import train_test_split
from ..data.preprocess import permutation
from ..data.dataset import NicheDataset
from ..graph.spatial import Spatial_KNN_Net
from .nn import scVAE,stNicheGat
from .loss import info_nce_loss
from ..utils import save_checkpoint

class stNiche_GAT:
    def __init__(self, work_dir: str = "stNicheGat", checkpoint_file : str = "checkpoint",
                 recover: bool = False, overwrite: bool = False,k_cutoff: int = 15,
                 input_dim: int = 50, latent_dim: int = 64,
                 sc_model_dir: str = "scVAE",
                 device=None):
        self.x = None
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.k_cutoff = k_cutoff

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = stNicheGat(input_dim, latent_dim,self.k_cutoff).to(self.device)
        if Path(sc_model_dir).exists():
            self.load_sc_model(model_dir=sc_model_dir)

        self.work_dir = Path(work_dir)
        if self.work_dir.exists():
            if recover:
                self.load(work_dir)
            else:
                if not overwrite:
                    raise FileExistsError
        else:
            self.work_dir.mkdir(parents=True, exist_ok=True)

        self.model_dir = Path(os.path.join(str(self.work_dir),checkpoint_file))
        if self.model_dir.exists():
            self.load_model()
        else:
            self.model_dir.mkdir(parents=True, exist_ok=True)


    def transfer_data(self,
                      adata_in: AnnData,
                    batch_col: str = "_batch",
                    loop:Optional[bool]=False,
                    n_jobs: int = 16
                     ):
        adata = adata_in.copy()
        if isinstance(adata.X, csc_matrix) or isinstance(adata.X, csr_matrix):
            adata.X = adata.X.todense()
        self.x = adata.X.astype(np.float32)
        np.save(self.work_dir / "x.npy", self.x)

        self.batch_idx = adata.obs[batch_col]
        torch.save(self.batch_idx, self.work_dir / "batch.pt")

        self.edge_index = Spatial_KNN_Net(adata,
                                           batch_col=batch_col,
                                           k_cutoff = self.k_cutoff,
                                           loop=loop,
                                           n_jobs = n_jobs)

        np.save(self.work_dir / "edge_index.npy", self.edge_index.numpy())

        edge0 = self.edge_index[0].cpu().numpy()
        edge1 = self.edge_index[1].cpu().numpy()
        N = self.x.shape[0]

        self.neighbor_list = [[] for _ in range(N)]
        for a, b in zip(edge0, edge1):
            self.neighbor_list[a].append(b)

        # 保存
        pickle.dump(self.neighbor_list, open(self.work_dir / "neighbor_list.pkl", "wb"))


    def load(self, from_dir: str) -> None:
        r"""
        Load saved results, should run after `register_data`

        Args:
            from_dir: directory to load from, default is `self.work_dir`
        """
        logger.info(f"Loading from {from_dir}")
        assert Path(from_dir).is_dir(), f"Directory {from_dir} not exists."
        self.work_dir = Path(from_dir)

        # load data
        self.x = np.load(self.work_dir / "x.npy").astype(np.float32)
        self.batch_idx = torch.load(self.work_dir / "batch.pt", weights_only=False)
        self.edge_index = torch.from_numpy(np.load(self.work_dir / "edge_index.npy"))
        self.neighbor_list = pickle.load(open(self.work_dir / "neighbor_list.pkl", "rb"))


    def fit(self,
            n_epochs: int = 100,
            batch_size: int = 256,
            lr: float = 1e-3,
            lambda_contrast : float = 1.0,
            temperature : float = 0.1,
            train_size: float = None,
           ):

        x_a = permutation(self.x)

        niche_dataset = NicheDataset(self.x, x_a, self.neighbor_list, device=self.device)

        # If using only a subset of the data
        if train_size is not None:
            assert 0 < train_size <= 1.0, "train_size must be in (0, 1]"

            N = niche_dataset.__len__()
            train_idx, _ = train_test_split(
                np.arange(N),
                train_size=train_size,
                random_state=42,
                shuffle=True
            )

            niche_dataset = Subset(niche_dataset, train_idx)

            logger.info(f"Using {train_size*100:.1f}% ({niche_dataset.__len__()}/{N}) cell niche data for training")

        dataloader = DataLoader(
            niche_dataset,
            batch_size=batch_size,
            shuffle=True,
        )


        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        print(f"Running training stNicheGat model", '          -          ',time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
        time1 = time.time()
        loss_list = []
        recon_niche_list = []

        contrast_list = []

        scaler = torch.cuda.amp.GradScaler()
        for epoch in trange(n_epochs, desc="Training"):

            self.model.train()
            total_loss, total_niche_recon, total_contrast = 0, 0, 0
            for i, b_data in enumerate(dataloader):
                x_c, x_n, x_n_a  = b_data

                niche_emb_pred, niche_emb, niche_emb_a, niche_recon = self.model(x_c, x_n, x_n_a)

                contrast_loss = info_nce_loss(niche_emb_pred, niche_emb, niche_emb_a,temperature)

                recon_niche_loss = F.mse_loss(niche_recon, x_n)


                loss = recon_niche_loss + lambda_contrast * contrast_loss

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()


                total_loss += loss.item()
                total_niche_recon += recon_niche_loss.item()
                total_contrast += contrast_loss.item()

            loss_list.append(total_loss/(i+1))
            recon_niche_list.append(total_niche_recon/(i+1))
            contrast_list.append(total_contrast/(i+1))

            if (epoch+1) % 10 == 0:  #
                save_checkpoint(self.model, optimizer, epoch, total_loss/(i+1), self.model_dir / f'st_checkpoint_epoch_{epoch}.pt')

            pickle.dump(loss_list,open(self.model_dir / "st_total_loss_list.pkl",'wb'))
            pickle.dump(recon_niche_list,open(self.model_dir / "st_recon_niche_loss_list.pkl",'wb'))
            pickle.dump(contrast_list,open(self.model_dir / "st_contrast_loss_list.pkl",'wb'))

        # 保存最终模型
        torch.save(self.model.state_dict(), self.model_dir / 'st_final_model.pt') #只保存模型weights
        time2 = time.time()
        print('Training stNicheGat model time: %.2f s' % (time2-time1))


    def load_model(self,
                   model_name: str = "st_final",
                   epoch:int = 100) -> None:
        if model_name == 'st_final':
            logger.info(f"Loading model from {self.model_dir / 'st_final_model.pt'}")
            self.model.load_state_dict(torch.load(self.model_dir / 'st_final_model.pt'))
        else:
            logger.info(f"Loading model from {self.model_dir / f'st_checkpoint_epoch_{epoch}.pt'}")
            checkpoint = torch.load(self.model_dir / f'st_checkpoint_epoch_{epoch-1}.pt')
            self.model.load_state_dict(checkpoint['model_state_dict'])

    def load_sc_model(self,
                   model_name: str = "sc_final",
                   model_dir: str = "scVAE",
                   epoch:int = 100) -> None:
        model_dir = Path(model_dir)
        sc_model = scVAE(self.input_dim, self.latent_dim).to(self.device)

        if model_name == 'sc_final':
            logger.info(f"Loading scVAE model from {model_dir / 'sc_final_model.pt'}")
            sc_model.load_state_dict(torch.load(model_dir / 'sc_final_model.pt'))
        else:
            logger.info(f"Loading scVAE model from {model_dir / f'sc_checkpoint_epoch_{epoch}.pt'}")
            checkpoint = torch.load(model_dir / f'sc_checkpoint_epoch_{epoch-1}.pt')
            sc_model.load_state_dict(checkpoint['model_state_dict'])
        self.model.encoder = deepcopy(sc_model.encoder)

    def infer(self, x: np.ndarray):
        emb_niche_list = []
        emb_cell_list = []


        dataset = TensorDataset(torch.tensor(x, dtype=torch.float32, device=self.device))
        dataloader = DataLoader(dataset, batch_size=2048, shuffle=False)

        self.model.eval()
        with torch.no_grad():
            for i, b_data in enumerate(dataloader):
                x_tmp = b_data[0]
                z_c,z_n = self.model.predict(x_tmp)

                emb_cell_list.append(z_c.cpu().numpy())
                emb_niche_list.append(z_n.cpu().numpy())


        return np.concatenate(emb_cell_list,0),np.concatenate(emb_niche_list,0)

    def transform(self, x: np.ndarray):
        """
        Only input center cell expression; output predicted niche embedding.
        """
        self.model.eval()
        with torch.no_grad():
            x_tensor = torch.tensor(x, dtype=torch.float32, device=self.device)
            z_c,z_n  = self.model.predict(x_tensor)

        return z_c.cpu().numpy(),z_n.cpu().numpy()
