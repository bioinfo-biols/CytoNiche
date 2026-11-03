import warnings
warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)
warnings.simplefilter("ignore", RuntimeWarning)
import time
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from anndata import AnnData
import scanpy as sc
import scipy.sparse as sp
import torch


from CytoNiche.data.preprocess import anndata_process

adata_sc=sc.read('data/sc_data.h5ad')

adata_st=sc.read('data/st_data.h5ad') # Prior spatial context

adata = anndata_process([adata_sc,adata_st],
                        ignore_batch=False,
                        min_genes=10,
                        min_cells=10,
                        call_hvg=2000)

#Cyto module: data integration for cell identity
from CytoNiche.model.sc import scVAE_MNN

sc_work_dir='./cyto'

cell_num, gene_num = adata.X.shape


model = scVAE_MNN(work_dir=sc_work_dir,
                  checkpoint_file = "checkpoint",
                  recover=True,
                  input_dim = gene_num,
                  latent_dim = 32)

if model.x is not None:
    print('The data already exists.')
else:
    model.transfer_data(adata_in = adata,
                    batch_col = "_batch",
                    n_pcs = 50,
                    k_mnn = 5,
                    ref_based = False,
                    use_faiss = True)


train =True
if train:
    model.fit(n_epochs=100,
            batch_size=512,
            lr = 0.001,
            lambda_contrast = 0.3,
            temperature = 0.1
             )

adata.obsm['X_cyto'],adata.layers['X_cyto'] = model.transform(adata.X)

np.save(model.work_dir / "X_cyto.npy", adata.obsm['X_cyto'])


#Niche module: from cell identity to niche identity
from CytoNiche.model.st import stNiche_GAT
work_dir='./niche'

adata_st = adata[adata.obs.data_type=='ST']
adata_st = adata_st[adata_st.obs.sort_values("_batch").index, :]


cell_num, gene_num = adata.X.shape


model = stNiche_GAT(work_dir=work_dir,
                  checkpoint_file = "checkpoint",
                  recover=True,
                  k_cutoff=8,
                  input_dim = gene_num,
                  latent_dim = 32,
                 sc_model_dir=os.path.join(sc_work_dir,'checkpoint')
                   )

if model.x is not None:
    print('The data already exists.')
else:
    model.transfer_data(adata_in = adata_st,
                        batch_col = "_batch"
                       )
train =True
if train:
    model.fit(n_epochs=100,
            batch_size=512,
            lr = 0.001,
            lambda_contrast = 0.1,
            temperature = 0.1,
             )
_,adata.obsm['X_niche'] = model.infer(adata.X)


np.save(model.work_dir / "X_niche.npy", adata.obsm['X_niche'])

adata.write('data/adata_CytoNiche.h5ad')