import os
import time
from tqdm import trange
from pathlib import Path
import numpy as np
from anndata import AnnData
from loguru import logger
import pickle
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from ..data.dataset import MNNDataset
from ..graph.mnn import cal_mnn
from .nn import scVAE
from .loss import nt_xent_loss
from ..utils import save_checkpoint
class scVAE_MNN:
    def __init__(self, work_dir: str = "scVAE", checkpoint_file : str = "checkpoint",
                 recover: bool = False, overwrite: bool = False,
                 input_dim: int = 50, latent_dim: int = 64, device=None):

        self.x = None
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = scVAE(input_dim, latent_dim).to(self.device)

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


    def transfer_data(self, adata_in:AnnData,
                            batch_col: str = "_batch",
                            n_pcs: int = 50,
                            k_mnn: int = 5,
                            ref_based: bool = False,
                            ref_batch: int = None,
                            use_faiss: bool = False,
                            n_jobs: int = -1):
        adata = adata_in.copy()
        if isinstance(adata.X, csc_matrix) or isinstance(adata.X, csr_matrix):
            adata.X = adata.X.todense()

        self.x = adata.X.astype(np.float32)
        np.save(self.work_dir / "x.npy", self.x)
        self.batch_idx = adata.obs[batch_col]
        torch.save(self.batch_idx, self.work_dir / "batch.pt")

        self.mnn_dict, self.mnn_cell_idx = cal_mnn(adata = adata,
                                                    batch_col = batch_col,
                                                    n_pcs = n_pcs,
                                                    k_mnn = k_mnn,
                                                    ref_based = ref_based,
                                                    ref_batch = ref_batch,
                                                    use_faiss = use_faiss
                                                )

        np.save(self.work_dir / "mnn_cell_idx.npy", self.mnn_cell_idx)
        torch.save(self.mnn_dict, self.work_dir / "mnn_dict.pt", pickle_protocol=5)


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

        if self.batch_idx is not None:
            self.mnn_cell_idx = np.load(self.work_dir / "mnn_cell_idx.npy")
            self.mnn_dict = torch.load(self.work_dir / "mnn_dict.pt", weights_only=False)


    def fit(self,
            n_epochs: int = 100,
            batch_size: int = 256,
            lr: float = 1e-3,
            lambda_contrast : float = 1.0,
            temperature : float = 0.1,
           ):

        mnn_dataset = MNNDataset(self.x, self.mnn_cell_idx, self.mnn_dict, device=self.device)


        dataloader = DataLoader(
            mnn_dataset,
            batch_size=batch_size,
            shuffle=True,
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        print(f"Running training scVAE model", '          -          ',time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
        time1 = time.time()
        loss_list = []
        recon_list = []
        contrast_list = []

        scaler = torch.cuda.amp.GradScaler()
        for epoch in trange(n_epochs, desc="Training"):
            self.model.train()
            total_loss, total_recon,total_contrast = 0, 0, 0
            for i, b_data in enumerate(dataloader):
                x1, x2  = b_data


                # Encode and reconstruct expression
                x1_recon, z1,= self.model(x1)
                x2_recon, z2,= self.model(x2)
                recon_loss = (F.mse_loss(x1_recon, x1) +
                              F.mse_loss(x2_recon, x2)) / 2

                contrast_loss = nt_xent_loss(z1, z2, temperature=temperature)

                loss = recon_loss + lambda_contrast*contrast_loss

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                # record
                total_loss += loss.item()
                total_recon += recon_loss.item()
                total_contrast += contrast_loss.item()

            loss_list.append(total_loss/(i+1))
            recon_list.append(total_recon/(i+1))
            contrast_list.append(total_contrast/(i+1))

            if (epoch+1) % 10 == 0:  #
                save_checkpoint(self.model, optimizer, epoch, total_loss/(i+1), self.model_dir / f'sc_checkpoint_epoch_{epoch}.pt')

            pickle.dump(loss_list,open(self.model_dir / "sc_total_loss_list.pkl",'wb'))
            pickle.dump(recon_list,open(self.model_dir / "sc_recon_loss_list.pkl",'wb'))
            pickle.dump(contrast_list,open(self.model_dir / "sc_contrast_loss_list.pkl",'wb'))


        torch.save(self.model.state_dict(), self.model_dir / 'sc_final_model.pt')
        time2 = time.time()
        print('Training scVAE model time: %.2f s' % (time2-time1))

    def load_model(self,
                   model_name: str = "sc_final",
                   epoch:int = 100) -> None:
        if model_name == 'sc_final':
            logger.info(f"Loading model from {self.model_dir / 'sc_final_model.pt'}")
            self.model.load_state_dict(torch.load(self.model_dir / 'sc_final_model.pt'))
        else:
            logger.info(f"Loading model from {self.model_dir / f'sc_checkpoint_epoch_{epoch}.pt'}")
            checkpoint = torch.load(self.model_dir / f'sc_checkpoint_epoch_{epoch-1}.pt')
            self.model.load_state_dict(checkpoint['model_state_dict'])

    def infer(self, x: np.ndarray):

        emb_list = []
        x_list = []
        dataset = TensorDataset(torch.tensor(x, dtype=torch.float32, device=self.device))
        dataloader = DataLoader(dataset, batch_size=2048, shuffle=False)

        self.model.eval()
        with torch.no_grad():
            for i, b_data in enumerate(dataloader):
                x_tmp = b_data[0]
                x_recon,z = self.model(x_tmp)
                emb_list.append(z.cpu().numpy())
                x_list.append(x_recon.cpu().numpy())

        return np.concatenate(emb_list,0), np.concatenate(x_list,0)


    def transform(self, x: np.ndarray):

        self.model.eval()
        with torch.no_grad():
            x_tensor = torch.tensor(x, dtype=torch.float32, device=self.device)
            x_recon,z = self.model(x_tensor)

        return z.cpu().numpy(),x_recon.cpu().numpy()
