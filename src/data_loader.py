import pandas as pd

def load_data(path="../data/Crop_recommendation.csv"):
    """Load dataset from CSV file."""
    return pd.read_csv(path)
