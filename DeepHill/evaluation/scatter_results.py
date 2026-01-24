# TODO: go on from here!

def visualize_correlation(
    lit_model,
    test_loader,
    test_stats,
    pred_store_path,
    hill_alpha,
    extrapolate_only=False,
):
    lit_model.eval()

    allp_flat, allt_flat = [], []

    with torch.no_grad():
        for x, sr, res, y in tqdm(test_loader, leave=False):
            preds = lit_model(x, sr, res)

            preds = preds[:, hill_alpha].cpu().numpy()
            targets = y[:, hill_alpha].cpu().numpy()
            res = res.cpu().numpy()

            if extrapolate_only:
                sr = sr.cpu().numpy()
                ind = sr > sr_threshold
                preds, targets, res = preds[ind], targets[ind], res[ind]

            res_ind = ((res * 25 - 1) / 2).astype(int)

            preds = np.exp(preds * test_std[res_ind, hill_alpha] +
                           test_mean[res_ind, hill_alpha]) - 1
            targets = np.exp(targets * test_std[res_ind, hill_alpha] +
                             test_mean[res_ind, hill_alpha]) - 1

            allp_flat.extend(preds.flatten())
            allt_flat.extend(targets.flatten())

    np.save(pred_store_path, np.array(allp_flat))

    corr = np.corrcoef(allp_flat, allt_flat)[0, 1]
    slope, intercept = np.polyfit(allp_flat, allt_flat, 1)

    print("Slope:", slope, "Intercept:", intercept)
    print("MSE:", mean_squared_error(allp_flat, allt_flat))

    plt.figure(figsize=(6, 6))
    plt.scatter(allp_flat, allt_flat, s=5, alpha=0.5)
    plt.plot(
        [min(allp_flat), max(allp_flat)],
        [min(allp_flat), max(allp_flat)],
        "k--",
    )
    plt.xlabel("Predicted species richness")
    plt.ylabel("Observed species richness")
    plt.title(f"Pearson Corr: {corr:.4f} (hill idx {hill_alpha})")
    plt.tight_layout()
    plt.show()
