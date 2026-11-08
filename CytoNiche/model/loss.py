import torch
import torch.nn.functional as F


def nt_xent_loss(z1, z2, temperature=0.1):
    # z1, z2: shape (N, D)
    N = z1.shape[0]

    # normalize (required for cosine similarity)
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    # concat embeddings: (2N, D)
    z = torch.cat([z1, z2], dim=0)

    # similarity matrix (cosine)
    sim = torch.mm(z, z.T) / temperature

    # remove self-sim
    mask = torch.eye(2*N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, -9e15)

    # positive pairs:
    # z1[i] ↔ z2[i]  (i < N)
    pos = torch.cat([
        torch.arange(N, 2*N),    # positives for z1
        torch.arange(0, N)       # positives for z2
    ]).to(z.device)

    labels = pos
    loss = F.cross_entropy(sim, labels)
    return loss


def info_nce_loss(anchor, positive, negative, temperature=0.1):
    """
    结合batch内负样本 + 显式负样本
    anchor:   (B, D)
    positive: (B, D)
    negative: (B, D) - 额外的硬负样本
    """
    B = anchor.shape[0]

    # L2 normalize
    anchor = F.normalize(anchor, dim=1)
    positive = F.normalize(positive, dim=1)
    negative = F.normalize(negative, dim=1)

    # 正样本相似度
    pos_sim = torch.sum(anchor * positive, dim=1, keepdim=True) / temperature  # (B, 1)

    # batch内负样本相似度
    batch_neg_sim = torch.mm(anchor, positive.T) / temperature  # (B, B)
    mask = torch.eye(B, dtype=torch.bool, device=anchor.device)
    batch_neg_sim = batch_neg_sim.masked_fill(mask, -9e15)  # 去除对角线

    # 显式负样本相似度
    explicit_neg_sim = torch.sum(anchor * negative, dim=1, keepdim=True) / temperature  # (B, 1)

    # 合并所有负样本
    all_neg_sim = torch.cat([batch_neg_sim, explicit_neg_sim], dim=1)  # (B, B+1)

    # InfoNCE损失
    logits = torch.cat([pos_sim, all_neg_sim], dim=1)  # (B, B+2), including the masked diagonal
    labels = torch.zeros(B, dtype=torch.long, device=anchor.device)  # 正样本在第0列

    loss = F.cross_entropy(logits, labels)
    return loss
