import pandas as pd
import numpy as np
from pathlib import Path
import geopandas as gpd

CANADA_DATA_DIR = Path(__file__).parents[2] / "empirical_data/CANADA/"

class CANADADataset:

    def __init__(self, data_dir=CANADA_DATA_DIR):
        self.data_dir = Path(data_dir)
        
        # Cache path for preprocessed arrays
        self.preprocessed_cache = self.data_dir / "preprocessed_cache.parquet"

    def read_species_data(self, bbox=None):
        species_dataframe_path = self.data_dir / "POE_PROV.gpkg"
        if species_dataframe_path.exists():
            placette = gpd.read_file(species_dataframe_path, layer="placette")
            espece_tot = gpd.read_file(species_dataframe_path, layer="espece_tot")
            print(placette.crs)
            print(placette.geometry)
            print("Points X range:", placette.geometry.x.min(), "to", placette.geometry.x.max())
            print("Points Y range:", placette.geometry.y.min(), "to", placette.geometry.y.max())
            placette["plot_geom"] = placette.geometry.buffer(11.28)
            placette["area_m2"] = placette["plot_geom"].area
            placette = placette[['id_poe', 'geometry', 'area_m2']]
            espece_tot = espece_tot[['id_poe', 'espece']]

            # copy eva preproc
            obs_areas = placette['area_m2'].values.astype(np.float32)
            coords = np.column_stack((
                placette.geometry.x.values,
                placette.geometry.y.values
            )).astype(np.float32)

            all_species = sorted(espece_tot['espece'].unique().tolist())
            species_to_idx = {sp: i for i, sp in enumerate(all_species)}
            print(len(all_species))

            n_plots = len(placette)
            n_species = len(all_species)

            record_ids = placette['id_poe'].values
            record_id_to_row = {rid: i for i, rid in enumerate(record_ids)}

            species_df_filtered = espece_tot[espece_tot['id_poe'].isin(record_id_to_row)]
            row_indices = species_df_filtered['id_poe'].map(record_id_to_row).values
            col_indices = species_df_filtered['espece'].map(species_to_idx).values
            species_matrix = np.zeros((n_plots, n_species), dtype=np.bool_)
            species_matrix[row_indices, col_indices] = True

            print(f"  Matrix shape: {species_matrix.shape} ({n_plots} plots × {n_species} species)")
            print(f"  Sparsity: {100 * (1 - species_matrix.sum() / species_matrix.size):.2f}%")

            df = pd.DataFrame({
                'area_m2': obs_areas,
            })
            df['geometry'] = gpd.points_from_xy(coords[:, 0], coords[:, 1])
            df = gpd.GeoDataFrame(df, geometry='geometry')
            species_df = pd.DataFrame(species_matrix, columns=all_species)
            df = pd.concat([df, species_df], axis=1)
            
            df.attrs['species_list'] = all_species

            if bbox is not None:
                original_count = len(df)
                bbox_gdf = gpd.GeoDataFrame([1], geometry=[bbox], crs="EPSG:4326")
                bbox_gdf = bbox_gdf.to_crs("EPSG:32198")
                bbox_transformed = bbox_gdf.geometry.iloc[0]
                df = df[df.geometry.intersects(bbox_transformed)]

            return df
        else:
            raise FileNotFoundError(f"Anonymised species data not found in {self.data_dir / 'anonymised'}. Did you download/anonymise the data?")


if __name__ == "__main__":

    can = CANADADataset()
    df = can.read_species_data()
    print(df.head())
    print(df.geometry)
    print("Points X range:", df.geometry.x.min(), "to", df.geometry.x.max())
    print("Points Y range:", df.geometry.y.min(), "to", df.geometry.y.max())
