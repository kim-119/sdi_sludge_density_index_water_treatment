import numpy as np
import pandas as pd


def mlss_mg_l_to_g_l(mlss_mg_l: float) -> float:
    if mlss_mg_l < 0:
        raise ValueError("MLSS must not be negative.")
    return mlss_mg_l / 1000


def calculate_svi(sludge_volume_ml_l: float, mlss_mg_l: float) -> float:
    if sludge_volume_ml_l < 0:
        raise ValueError("Sludge volume must not be negative.")
    if mlss_mg_l <= 0:
        raise ValueError("MLSS must be greater than zero.")

    mlss_g_l = mlss_mg_l_to_g_l(mlss_mg_l)
    return sludge_volume_ml_l / mlss_g_l


def calculate_sdi(svi: float) -> float:
    if svi <= 0:
        raise ValueError("SVI must be greater than zero.")
    return 100 / svi


def add_sludge_indices(
    df: pd.DataFrame,
    sv_column: str = "SV",
    mlss_column: str = "MLSS",
    svi_column: str = "SVI",
    sdi_column: str = "SDI"
) -> pd.DataFrame:
    result = df.copy()

    valid_mask = (
        result[sv_column].notna()
        & result[mlss_column].notna()
        & (result[sv_column] >= 0)
        & (result[mlss_column] > 0)
    )

    result[svi_column] = np.nan
    result[sdi_column] = np.nan

    mlss_g_l = result.loc[valid_mask, mlss_column] / 1000
    result.loc[valid_mask, svi_column] = result.loc[valid_mask, sv_column] / mlss_g_l

    sdi_valid_mask = result[svi_column].notna() & (result[svi_column] > 0)
    result.loc[sdi_valid_mask, sdi_column] = 100 / result.loc[sdi_valid_mask, svi_column]

    return result


if __name__ == "__main__":
    sample_df = pd.DataFrame({
        "SV": [250, 300, 450, 600, np.nan, 400],
        "MLSS": [3000, 3500, 3000, 2500, 3200, 0]
    })

    output_df = add_sludge_indices(sample_df)
    print(output_df)
