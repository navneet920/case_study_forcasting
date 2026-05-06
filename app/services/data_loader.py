import pandas as pd
from app.core.config import DATE_COL, STATE_COL, TARGET_COL, FREQ


def load_excel_data(path) -> pd.DataFrame:
    df = pd.read_excel(path)
    required = {STATE_COL, DATE_COL, TARGET_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[STATE_COL, DATE_COL])
    df[STATE_COL] = df[STATE_COL].astype(str).str.strip()
    return df.sort_values([STATE_COL, DATE_COL]).reset_index(drop=True)


def prepare_state_series(df: pd.DataFrame, state: str) -> pd.DataFrame:
    sdf = df[df[STATE_COL] == state][[DATE_COL, TARGET_COL]].copy()
    if sdf.empty:
        raise ValueError(f"No data found for state: {state}")

    # If duplicate state-date rows exist, aggregate them.
    sdf = sdf.groupby(DATE_COL, as_index=False)[TARGET_COL].sum()
    sdf = sdf.set_index(DATE_COL).sort_index()

    # Convert to complete weekly index; missing weeks are interpolated/filled.
    full_idx = pd.date_range(sdf.index.min(), sdf.index.max(), freq=FREQ)
    sdf = sdf.reindex(full_idx)
    sdf.index.name = DATE_COL
    sdf[TARGET_COL] = sdf[TARGET_COL].interpolate(method="time").ffill().bfill()
    return sdf.reset_index()
