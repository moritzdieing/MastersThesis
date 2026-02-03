# Data compilation for EVA/GIFT biodiversity samples

## Overview
This folder contains data-processing scripts used to compile species-richness training datasets from EVA and GIFT plot data, enriched with environmental raster features.

## Contents
- [compile_gift_dataset.py](compile_gift_dataset.py): Builds a GIFT plot-level dataset, computes species richness, and attaches environmental feature statistics.
- [compile_sbcv_eva_datasets.py](compile_sbcv_eva_datasets.py): Generates spatial block cross-validation (SBCV) folds from EVA plots, creates random spatial units, computes species richness, and extracts environmental features for train/val/test splits.
- data_processing/: Supporting utilities for spatial folds, species-richness compilation, and environmental feature extraction.
- environmental_features/: Cached raster sources (e.g., CHELSA climate, DEM, land cover).
- EVA/, GIFT/: Intermediate input data folders (expected by the scripts).