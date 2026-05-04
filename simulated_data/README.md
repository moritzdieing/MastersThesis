# Synthetic Richness Model Data Generation

Synthetic vegetation plot data is generated using a **radial niche model** implemented in `scripts/synthetic_distribution_model/simulator.py`. The final dataset is produced by:

```
generate_richness_model_data.py
```

## Overview

The **simulator** generates:

* Species-specific suitability across a spatial grid
* Latent individual counts per species and location
* Presence-only vegetation plots via biased sampling

## Generative Process

1. **Environment**
   A spatial grid of pixels, each with coordinates and environmental features.

2. **Species niches**
   Each species is assigned:

   * A niche centre (sampled from existing pixels)
   * A niche width (log-normal)
   * A baseline abundance (Gamma, normalized across species)

   Suitability is a radial (Gaussian) function of environmental distance, passed through a logistic transform.

3. **Latent abundances**
   Individuals per species and pixel are sampled from a Poisson distribution based on suitability.

4. **Plot sampling**
   Pixels are sampled with spatial bias. Within each sampled pixel:

   * All individuals are recorded if few
   * Otherwise, a fixed-size subsample is drawn

5. **Observations**
   Each plot reports only the set of species present (presence-only data).

## Output

A dataset of vegetation plots with:

* Plot coordinates
* Detected species IDs

This setup is useful for benchmarking species richness and distribution models under controlled but realistic conditions.
