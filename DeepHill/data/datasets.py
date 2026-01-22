import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional

class HillDataset(Dataset):
  def __init__(self, X: np.ndarray, Y: np.ndarray, selectors: np.ndarray, hill_alpha: Optional[int] = None):
    self.data = X.transpose(0,3,1,2) # swap such that feature dimension into "2nd position"
    self.labels = Y
    self.selectors = selectors
    self.hill_alpha = hill_alpha

  def __len__(self):
    return len(self.data)

  def __getitem__(self, idx: int):
    s = self.selectors[idx]

    sample = self.data[idx]
    label = self.labels[idx, s, :-1]
    sampling_rate = self.labels[idx, s, -1]

    if self.hill_alpha is not None:
      label = np.expand_dims(label[self.hill_alpha], axis=0)
    res = (s * 2 + 1) / 25

    return sample, sampling_rate, res, label