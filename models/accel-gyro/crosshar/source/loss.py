"""NT-Xent contrastive loss, ported from CrossHAR's loss.py (unchanged)."""
import torch
import torch.nn as nn
import numpy as np


class NTXentLoss(nn.Module):
    def __init__(self, device, batch_size, temperature=0.5, use_cosine_similarity=True):
        super().__init__()
        self.batch_size = batch_size
        self.temperature = temperature
        self.device = device
        self.softmax = nn.Softmax(dim=-1)
        self.mask_samples_from_same_repr = self._get_correlated_mask(batch_size).to(device)
        self.similarity_function = self._get_similarity_function(use_cosine_similarity)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

    @staticmethod
    def _get_similarity_function(use_cosine_similarity):
        if use_cosine_similarity:
            cos = nn.CosineSimilarity(dim=-1)
            return lambda x, y: cos(x.unsqueeze(1), y.unsqueeze(0))
        return lambda x, y: torch.tensordot(x.unsqueeze(1), y.T.unsqueeze(0), dims=2)

    @staticmethod
    def _get_correlated_mask(batch_size):
        diag = np.eye(2 * batch_size)
        l1 = np.eye(2 * batch_size, 2 * batch_size, k=-batch_size)
        l2 = np.eye(2 * batch_size, 2 * batch_size, k=batch_size)
        mask = torch.from_numpy(diag + l1 + l2)
        mask = (1 - mask).type(torch.bool)
        return mask

    def forward(self, zis, zjs):
        batch_size = zis.size(0)
        representations = torch.cat([zjs, zis], dim=0)
        similarity_matrix = self.similarity_function(representations, representations)

        l_pos = torch.diag(similarity_matrix, batch_size)
        r_pos = torch.diag(similarity_matrix, -batch_size)
        positives = torch.cat([l_pos, r_pos]).view(2 * batch_size, 1)

        mask = self._get_correlated_mask(batch_size).to(self.device)
        negatives = similarity_matrix[mask].view(2 * batch_size, -1)

        logits = torch.cat((positives, negatives), dim=1)
        logits /= self.temperature

        labels = torch.zeros(2 * batch_size).to(self.device).long()
        loss = self.criterion(logits, labels)
        return loss / (2 * batch_size)
