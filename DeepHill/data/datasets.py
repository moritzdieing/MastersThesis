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
    s = int(self.selectors[idx])

    sample = torch.from_numpy(self.data[idx])          # float32
    label = self.labels[idx, s, :-1]
    sampling_rate = self.labels[idx, s, -1]

    if self.hill_alpha is not None:
      label = label[self.hill_alpha : self.hill_alpha + 1]

    label = torch.from_numpy(label)                     # float32
    sampling_rate = torch.tensor(sampling_rate, dtype=torch.float32)

    res = torch.tensor((s * 2 + 1) / 25, dtype=torch.float32)

    return sample, sampling_rate, res, label