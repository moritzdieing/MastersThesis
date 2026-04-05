import torch

from DipsNet.config import DataConfig
from DipsNet.evaluation.plot_country_comparison import seaborn_boxplot_country_comparison

from scripts.utils import get_folder_path

if __name__ == "__main__":
    countries = {"czech": "Czech Republic", "ned": "Netherlands","canada": "Canada"}
    metric = "rmse"

    seaborn_boxplot_country_comparison(countries, metric) # new with seaborn