You need to create a synthetic simulator of vegetation plots. 

The model should comprise three key components: 
 
- a niche model that calculates a suitability map for each species based on environmental variables.
  - takes as input the number of species, and an xarray of environmental variables
  - outputs an other xarray, where each spatial cell is a vector of suitability for each species.
  - A radial basis function is a good idea to implement the niche model. 
  - the resulting species rank vs suitability distribution should have a shape that can be controlled via parameters, with the final aim to be able to change its tail.
- a function that generates synthetic species individual counts based on these probabilities, in a stochastic fashion.
  - You must use a Poisson process to generate the individual counts.
- a function that creates a dataset of observations (vegetation plots) from the synthetic individual counts data. 
  - An observation is a random sampling of a subset of individuals within the selected pixel
  - The observations should have a spatial bias, that can be controlled via parameters.
  - Two objects must be returned: the metadata of the plot (id, longitude, latitude), and a dictionary containing the list of species observed at this location.
