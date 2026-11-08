import torch
from torch import Tensor
import torch.nn as nn
from torch_geometric.nn import GATConv, global_mean_pool


class sc_Encoder(nn.Module):
    def __init__(self, input_dim: int = 50, latent_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, latent_dim)
        )

    def forward(self, x):

        return self.encoder(x)


class sc_Decoder(nn.Module):
    def __init__(self, latent_dim: int = 64, output_dim: int = 50):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, z):
        return self.decoder(z)


class scVAE(nn.Module):
    def __init__(self, input_dim: int = 50, latent_dim: int = 64):
        super().__init__()

        self.encoder = sc_Encoder(input_dim, latent_dim)

        self.decoder = sc_Decoder(latent_dim, input_dim)

    def forward(self, x):

        z = self.encoder(x)
        x_recon = self.decoder(z)

        return x_recon, z

class BatchedGATEncoder(nn.Module):
    """
    Batched GAT encoder with a growable cache of independent neighborhood graphs.
    max_batch is the initial cache capacity, not a limit on the input batch size.
    """

    def __init__(self, emb_dim: int, K: int, max_batch: int = 256, heads: int = 4, dropout: float = 0.1):
        super().__init__()

        if K < 1 or max_batch < 1:
            raise ValueError("K and max_batch must be positive")

        self.K = K
        self.max_batch = max_batch

        # ---- GAT Layer ----
        self.gat = GATConv(emb_dim, emb_dim // heads, heads=heads, concat=True)
        self.pool_mlp = nn.Sequential(
                                        nn.Linear(emb_dim, emb_dim),
                                        nn.ReLU()
                                            )
        self.dropout = nn.Dropout(dropout)

        # ---- Precompute full batched edge_index ----
        edge_index_full = self._make_batched_edge_index(max_batch, K)
        self.register_buffer("edge_index_full", edge_index_full)  # stored on GPU/CPU automatically

    @staticmethod
    def _make_fully_connected_edge_index(num_nodes: int):
        rows = []
        cols = []
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i == j:
                    continue
                rows.append(i)
                cols.append(j)
        return torch.tensor([rows, cols], dtype=torch.long)

    def _make_batched_edge_index(self, batch_size: int, K: int):
        single = self._make_fully_connected_edge_index(K)
        rows, cols = single

        rows_list = []
        cols_list = []
        for b in range(batch_size):
            offset = b * K
            rows_list.append(rows + offset)
            cols_list.append(cols + offset)

        rows = torch.cat(rows_list, dim=0)
        cols = torch.cat(cols_list, dim=0)
        return torch.stack([rows, cols], dim=0)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Cache capacity can differ between a checkpoint and a new instance.
        # Preserve compatibility with existing checkpoints containing this buffer.
        saved_edges = state_dict.get(prefix + "edge_index_full")
        if saved_edges is not None:
            self.edge_index_full = self.edge_index_full.new_empty(saved_edges.shape)

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )
        edges_per_graph = self.K * (self.K - 1)
        if edges_per_graph > 0:
            self.max_batch = self.edge_index_full.shape[1] // edges_per_graph

    def forward(self, z: torch.Tensor):
        """
        z: (B, K, latent_dim)
        """
        if z.ndim != 3:
            raise ValueError("Expected z with shape (B, K, emb_dim)")
        B, K, G = z.shape
        if B < 1 or K != self.K:
            raise ValueError(f"Expected B > 0 and K={self.K}, got B={B}, K={K}")

        # reshape node features
        h = z.reshape(B * K, G)

        # ----- use precomputed edge_index -----
        # number of edges per graph
        E_single = K * (K - 1)
        total_edges = B * E_single

        # Grow only when needed; smaller batches reuse a prefix of the cache.
        if B > self.max_batch:
            self.edge_index_full = self._make_batched_edge_index(B, self.K).to(
                device=z.device
            )
            self.max_batch = B

        edge_index = self.edge_index_full[:, :total_edges]

        # GAT
        h = self.gat(h, edge_index)
        h = self.dropout(h)

        # pooling
        batch_index = torch.arange(B, device=h.device).repeat_interleave(K)
        pooled = global_mean_pool(h, batch_index)

        pooled = self.pool_mlp(pooled)
        return pooled


class NichePredictor(nn.Module):
    def __init__(self, input_dim: int, emb_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, x):
        return self.net(x)

class NicheDecoder(nn.Module):

    def __init__(self, emb_dim: int, K: int, gene_num: int):
        super().__init__()
        self.K = K
        self.gene_num = gene_num
        self.net = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(emb_dim, K * gene_num),
        )

    def forward(self, z):
        # z: (B, emb_dim)
        out = self.net(z)                 # (B, K*gene_num)
        out = out.view(z.size(0), self.K, self.gene_num)
        return out                         # (B, K, gene_num)


class stNicheGat(nn.Module):
    def __init__(self, input_dim: int = 50, latent_dim: int = 64, k_n: int = 10):
        super().__init__()

        self.encoder = sc_Encoder(input_dim, latent_dim)

        self.gat_encoder = BatchedGATEncoder(latent_dim,k_n)

        self.decoder = NicheDecoder(latent_dim,k_n,input_dim)

        self.predictor = NichePredictor(latent_dim,latent_dim)

    def Neighbor_forward(self, x_n: Tensor) -> Tensor:
        # flatten 0 and 1 dim only
        batch, num_neighbor = x_n.size(0), x_n.size(1)
        x_n = torch.flatten(x_n, start_dim=0, end_dim=1)
        z_n = self.encoder(x_n)
        z_n = z_n.reshape(batch, num_neighbor, -1)
        return z_n

    def forward(self, x_c, x_n, x_a):

        z_c = self.encoder(x_c)

        z_n = self.Neighbor_forward(x_n)
        z_n_a = self.Neighbor_forward(x_a)

        niche_emb_pred = self.predictor(z_c)               # (B, emb_dim)
        niche_emb = self.gat_encoder(z_n)
        niche_emb_a = self.gat_encoder(z_n_a)

        niche_recon = self.decoder(niche_emb)

        return niche_emb_pred, niche_emb, niche_emb_a, niche_recon

    @torch.no_grad()
    def predict(self, x_c):
        """
        inference mode: only use the center cell expression
        return niche_emb_pred (B, latent_dim)
        """
        z_c = self.encoder(x_c)          # center latent
        niche_emb_pred = self.predictor(z_c)

        return z_c,niche_emb_pred
