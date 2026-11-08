"""Checkpoint persistence used by the Cyto and Niche trainers."""
import torch


def save_checkpoint(model, optimizer, epoch ,train_loss,path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': train_loss,
    }, path)
