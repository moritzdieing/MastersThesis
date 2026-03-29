import torch
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
import contextily as cx

from DeepHill.data.empirical_preproc import create_crossval_loaders  
from DeepHill.model.deephill_model import DeepHillModel
from scripts.empirical_data.load_predictions import load_predictions

COUNTRY = "ned"
CODE = "Netherlands" # Czechia, Netherlands, Canada
RES = 1

# Canada: EPSG:32198, EPSG:3035

if __name__ == '__main__':
    # always make sure to load weibull
    preds, targets, gdf = load_predictions(data_location=COUNTRY, overwrite_location=f"test_grid/{COUNTRY}", add_to_metadata=True, evaluate=False)
    gdf_avg = (
        gdf.groupby(gdf.geometry)
        .agg({"pred_sr": "mean"})
        .reset_index()
    )

    gdf_avg = gpd.GeoDataFrame(gdf_avg, geometry="geometry", crs="EPSG:3035")

    # Ensure your gdf is in projected CRS for proper plotting
    gdf = gdf_avg.to_crs(epsg=3857)

    # Load Czech border for overlay (same CRS as gdf)
    # Load country (rough boundary)
    url_country = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson"
    world = gpd.read_file(url_country)
    country = world[world.ADMIN == CODE].to_crs(epsg=3857)

    # Load land
    url_land = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_land.geojson"
    land = gpd.read_file(url_land).to_crs(epsg=3857)

    # Intersect → Netherlands land only (water removed!)
    country_land = gpd.overlay(country, land, how="intersection")

    # Clip your grid
    gdf_clipped = gpd.clip(gdf, country_land)

    # Keep only European part via bounding box
    # xmin, ymin = -1e6, 6e6
    #xmax, ymax = 1e6, 8e6

    #gdf_border = gdf_border.cx[xmin:xmax, ymin:ymax]

    # Now clip
    # gdf_clipped = gpd.clip(gdf, gdf_border)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(10, 12))

    # netherlands: 1750 (start 250, interval 250)
    # czech: 2250
    # canada: 200 (start 100, interval 50)
    vmax = 1750
    ticks = np.arange(250, vmax, 250)  # interval = 5 (adjust as needed)

    # Plot 5x5 km squares
    gdf_clipped.plot(
        column="pred_sr",
        cmap="viridis",
        edgecolor="none",  # remove cell borders if you want smooth color
        alpha=0.9,
        legend=True,
        legend_kwds={"label": "Predicted Species Richness", "shrink": 0.35, "ticks": ticks},
        vmin=0,
        vmax=vmax,
        ax=ax,
        rasterized=True
    )

    # Overlay Czech border
    # gdf_border.boundary.plot(ax=ax, edgecolor="black", linewidth=1.2)

    # Add basemap
    cx.add_basemap(ax, crs=gdf.crs, source=cx.providers.CartoDB.Positron)#, source=cx.providers.CartoDB.PositronNoLabels)

    # Styling
    ax.set_axis_off()
    ax.set_title(f"Resolution {RES}x{RES}km", fontsize=14, pad=12)
    plt.tight_layout()

    # Save figure
    plt.savefig(
        f"results/plots/country_heatmap/{COUNTRY}/{COUNTRY}_pred_{RES}x{RES}_complete.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    
    """ if plot targets aswell:
    fig, ax = plt.subplots(figsize=(10,10))
    gdf.plot(
        column="target_sr",
        cmap="viridis",
        legend=True,
        ax=ax
    )
    # generated with normal model if not stated otherwise
    ax.set_title("Predicted Species Richness")
    plt.savefig('results/plots/country_heatmap/czech_target_5x5.png', dpi=300, bbox_inches="tight")
    plt.close(fig)"""
    print('Done!')