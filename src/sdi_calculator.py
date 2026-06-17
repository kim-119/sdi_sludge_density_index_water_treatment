def calculate_svi(sludge_volume_ml_l: float, mlss_g_l: float) -> float:
    if sludge_volume_ml_l < 0:
        raise ValueError("Sludge volume must not be negative.")
    if mlss_g_l <= 0:
        raise ValueError("MLSS must be greater than zero.")
    return sludge_volume_ml_l / mlss_g_l


def calculate_sdi(svi: float) -> float:
    if svi <= 0:
        raise ValueError("SVI must be greater than zero.")
    return 100 / svi


if __name__ == "__main__":
    sv = 250.0
    mlss_g_l = 3.0

    svi = calculate_svi(sv, mlss_g_l)
    sdi = calculate_sdi(svi)

    print(f"SV       : {sv} mL/L")
    print(f"MLSS     : {mlss_g_l} g/L")
    print(f"SVI      : {svi:.2f} mL/g")
    print(f"SDI      : {sdi:.2f} g/100mL")
