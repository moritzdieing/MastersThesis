
import numpy as np
import torch
from tqdm import tqdm

def evaluate_single_model(lit_model, device, test_loader, test_stats, hill_alpha, sr_threshold=1.0, extrapolate_only=False, empirical_data=False, side_length=25, transform_back=True):
    lit_model.eval()

    allp_flat, allt_flat = [], []

    with torch.no_grad():
        for x, sr, res, y in tqdm(test_loader, leave=False):
            x, sr, res, y = x.to(device), sr.to(device), res.to(device), y.to(device)
            preds = lit_model(x, sr, res)

            preds = preds[:, hill_alpha].cpu().numpy()
            targets = y[:, hill_alpha].cpu().numpy()
            res = res.cpu().numpy()

            # in case we only want extrapolations sample for sampling rate threshold models
            if extrapolate_only:
                sr = sr.cpu().numpy()
                ind = sr > sr_threshold
                preds, targets, res = preds[ind], targets[ind], res[ind]

            # backtransform normalization
            if transform_back:
                if empirical_data:
                    mean = float(test_stats[0].flat[hill_alpha])
                    std  = float(test_stats[1].flat[hill_alpha])
                    preds   = np.exp(preds * std + mean) - 1
                    # targets = np.exp(targets * std + mean) - 1
                else:
                    res_ind = ((res * side_length - 1) / 2).astype(int)
                    preds = np.exp(preds * test_stats[1][res_ind, hill_alpha] +
                                test_stats[0][res_ind, hill_alpha]) - 1
                    targets = np.exp(targets * test_stats[1][res_ind, hill_alpha] +
                                test_stats[0][res_ind, hill_alpha]) - 1

            allp_flat.extend(preds.flatten())
            allt_flat.extend(targets.flatten())
            
    return np.array(allp_flat), np.array(allt_flat)