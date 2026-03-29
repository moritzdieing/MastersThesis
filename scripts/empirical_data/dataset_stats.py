
import torch

from DeepHill.data.empirical_preproc import load_fold_data

import torch

def dataset_stats(ds, name="dataset"):
    y = torch.tensor(ds.labels, dtype=torch.float32).flatten()
    sr = torch.tensor(ds.sr).flatten()
    res = torch.tensor(ds.res).flatten()

    print(f"\n=== {name.upper()} ===")
    print(f"N samples: {len(y)}")

    # ---- Target stats ----
    print("\nTarget y:")
    print(f"  min / max: {y.min():.3f} / {y.max():.3f}")
    print(f"  mean / std: {y.mean():.3f} / {y.std():.3f}")
    print(f"  q90 / q95 / q99: "
          f"{torch.quantile(y, 0.9):.3f} / "
          f"{torch.quantile(y, 0.95):.3f} / "
          f"{torch.quantile(y, 0.99):.3f}")

    # ---- Sampling rate stats ----
    print("\nSampling rate:")
    print(f"  min / max: {sr.min():.3f} / {sr.max():.3f}")
    print(f"  q10 / q50 / q90: "
          f"{torch.quantile(sr, 0.1):.3f} / "
          f"{torch.quantile(sr, 0.5):.3f} / "
          f"{torch.quantile(sr, 0.9):.3f}")

    # ---- Resolution stats ----
    print("\nResolution:")
    print(f"  min / max: {res.min():.3f} / {res.max():.3f}")
    print(f"  mean / std: {res.mean():.3f} / {res.std():.3f}")

    # ---- Correlations ----
    def corr(a, b):
        return torch.corrcoef(torch.stack([a, b]))[0, 1]

    print("\nCorrelations:")
    print(f"  corr(y, sr): {corr(y, sr):.3f}")
    print(f"  corr(y, res): {corr(y, res):.3f}")

    # ---- Joint extreme diagnostic ----
    high_y = y > torch.quantile(y, 0.9)
    high_sr = sr > torch.quantile(sr, 0.9)
    joint = (high_y & high_sr).sum()

    print("\nJoint extremes:")
    print(f"  y > q90 & sr > q90: {joint} samples "
          f"({joint / len(y) * 100:.2f}%)")

if __name__ == "__main__":
    for fold in range(6):
        train_ds, val_ds, test_ds, test_stat = load_fold_data(fold)
        dataset_stats(train_ds, f"fold {fold} – train")
        dataset_stats(val_ds, f"fold {fold} – val")
        dataset_stats(test_ds, f"fold {fold} – test")