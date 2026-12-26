
import numpy as np
import pandas as pd


def create_features(df):
    """
    Create new features for agriculture yield prediction.
    """

    df = df.copy()

    # 1. Temperature range
    df["temperature_range"] = (
        df["seasonal_max_temp_c"] -
        df["seasonal_min_temp_c"]
    )

    # 2. Rainfall and temperature interaction
    df["rainfall_temperature_interaction"] = (
        df["seasonal_rainfall_mm"] *
        df["seasonal_avg_temp_c"]
    )

    # 3. Rainfall per rainy day
    df["rainfall_per_rainy_day"] = np.where(
        df["rainy_days"] > 0,
        df["seasonal_rainfall_mm"] / df["rainy_days"],
        0
    )

    # 4. Weather coverage
    df["weather_coverage_percent"] = np.where(
        df["expected_days"] > 0,
        df["weather_days"] / df["expected_days"] * 100,
        0
    )

    # 5. Soil depth-weighted averages
    weights = np.array([5, 10, 15]) / 30

    soil_features = {
        "avg_nitrogen": [
            "nitrogen_g_kg_0-5cm",
            "nitrogen_g_kg_5-15cm",
            "nitrogen_g_kg_15-30cm"
        ],
        "avg_organic_carbon": [
            "organic_carbon_g_kg_0-5cm",
            "organic_carbon_g_kg_5-15cm",
            "organic_carbon_g_kg_15-30cm"
        ],
        "avg_clay": [
            "clay_percent_0-5cm",
            "clay_percent_5-15cm",
            "clay_percent_15-30cm"
        ],
        "avg_sand": [
            "sand_percent_0-5cm",
            "sand_percent_5-15cm",
            "sand_percent_15-30cm"
        ],
        "avg_silt": [
            "silt_percent_0-5cm",
            "silt_percent_5-15cm",
            "silt_percent_15-30cm"
        ],
        "avg_cec": [
            "cec_cmol_kg_0-5cm",
            "cec_cmol_kg_5-15cm",
            "cec_cmol_kg_15-30cm"
        ],
        "avg_bulk_density": [
            "bulk_density_g_cm3_0-5cm",
            "bulk_density_g_cm3_5-15cm",
            "bulk_density_g_cm3_15-30cm"
        ]
    }

    for new_column, old_columns in soil_features.items():
        df[new_column] = df[old_columns].to_numpy() @ weights

    return df
