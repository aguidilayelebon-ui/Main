#!/usr/bin/env python3
"""
ERA5 MENSUEL (Copernicus CDS) : PRÉCIPITATIONS TOTALES (cumul mensuel, mm/mois)
Stations : Maroua et Garoua (Cameroun), janvier 1996 -> dernier mois disponible de 2026
Jeu de données : reanalysis-era5-single-levels-monthly-means
Sortie : CSV mensuel (une colonne par ville)

Pré-requis :
    pip install cdsapi xarray netcdf4 pandas numpy scipy
    Compte sur https://cds.climate.copernicus.eu + licence du jeu de données acceptée
    Fichier ~/.cdsapirc (Windows : C:\\Users\\<nom>\\.cdsapirc) :
        url: https://cds.climate.copernicus.eu/api
        key: <VOTRE-CLE-API>
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd
import xarray as xr

# ----------------------------- PARAMÈTRES -----------------------------
CITIES = {
    "Maroua": (10.59, 14.32),   # (lat, lon)
    "Garoua": (9.30, 13.40),
}
YEAR_START, YEAR_END = 1996, 2026
LAST_MONTH_YEAR_END = 10        # le script réessaie automatiquement avec moins de mois si indisponible
AREA = [10.9, 13.1, 9.0, 14.6]  # [Nord, Ouest, Sud, Est]
DATASET = "reanalysis-era5-single-levels-monthly-means"
VAR_CDS = "total_precipitation"
VAR_CANDIDATES = ("tp", "total_precipitation")      # noms possibles dans le NetCDF
OUT = Path("era5_mensuel_precipitation")
RAW = OUT / "raw"
CSV_NAME = "precipitation_mensuelle_Maroua_Garoua_1996_2026.csv"
# ---------------------------------------------------------------------

AUTH_WORDS = ("licence", "license", "401", "403", "unauthorized", "authenticat", "api key", ".cdsapirc")


def get_client():
    try:
        import cdsapi
    except ImportError:
        sys.exit("Paquet manquant : pip install cdsapi xarray netcdf4 pandas numpy scipy")
    return cdsapi.Client()


def retrieve(client, request, target: Path):
    """Télécharge en essayant plusieurs syntaxes (anciennes/nouvelles versions de cdsapi)."""
    base = dict(request)
    no_dl = {k: v for k, v in base.items() if k != "download_format"}
    old = {k: v for k, v in no_dl.items() if k != "data_format"}
    old["format"] = "netcdf"
    last = None
    for req in (base, no_dl, old):
        try:
            client.retrieve(DATASET, req, str(target))
            return
        except Exception as e:  # noqa: BLE001
            last = e
            msg = str(e).lower()
            print(f"  ! {type(e).__name__}: {str(e)[:300]}")
            if any(w in msg for w in AUTH_WORDS) or "format" not in msg:
                break
    if target.exists():
        target.unlink()
    raise last


def download(client, years, months, tag) -> Path:
    target = RAW / f"era5_monthly_{VAR_CDS}_{tag}.nc"
    if target.exists() and target.stat().st_size > 0:
        return target
    request = {
        "product_type": "monthly_averaged_reanalysis",
        "variable": VAR_CDS,
        "year": [str(y) for y in years],
        "month": [f"{m:02d}" for m in months],
        "time": "00:00",
        "area": AREA,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    print(f"→ Téléchargement {VAR_CDS} {tag}")
    retrieve(client, request, target)
    return target


def download_current_year(client):
    """Année en cours : essaie LAST_MONTH_YEAR_END, puis moins de mois si indisponible."""
    for last in range(LAST_MONTH_YEAR_END, 0, -1):
        try:
            return download(client, [YEAR_END], range(1, last + 1), f"{YEAR_END}_m{last:02d}")
        except Exception as e:  # noqa: BLE001
            if any(w in str(e).lower() for w in AUTH_WORDS):
                raise
            print(f"  ! {YEAR_END} jusqu'au mois {last} indisponible, on réduit d'un mois")
    return None


def open_nc(path: Path) -> xr.Dataset:
    """Ouvre un NetCDF (ZIP, expver, noms de coordonnées variables)."""
    if zipfile.is_zipfile(path):
        folder = path.with_suffix("")
        folder.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as z:
            z.extractall(folder)
        ds = xr.merge([xr.open_dataset(f) for f in sorted(folder.glob("*.nc"))], compat="override")
    else:
        ds = xr.open_dataset(path)
    if "expver" in ds.dims:
        ds = ds.sel(expver=1, drop=True).combine_first(ds.sel(expver=5, drop=True))
    ren = {}
    for new, olds in (("valid_time", ("time", "date")), ("latitude", ("lat",)), ("longitude", ("lon",))):
        if new not in ds.coords:
            for o in olds:
                if o in ds.coords or o in ds.dims:
                    ren[o] = new
                    break
    ds = ds.rename(ren)
    return ds.sortby("latitude").load()


def pick_var(ds: xr.Dataset) -> str:
    for n in VAR_CANDIDATES:
        if n in ds.data_vars:
            return n
    cands = [v for v in ds.data_vars if ds[v].ndim >= 3]
    if not cands:
        raise KeyError(f"Variable introuvable. Contenu du fichier : {list(ds.data_vars)}")
    return cands[0]


def extract(ds: xr.Dataset) -> pd.DataFrame:
    var = pick_var(ds)
    print(f"  variable NetCDF utilisée : {var}  (unités : {ds[var].attrs.get('units', '?')})")
    data = {}
    for city, (lat, lon) in CITIES.items():
        pt = ds[var].interp(latitude=lat, longitude=lon, method="linear").squeeze(drop=True)
        data[city] = pd.Series(pt.values, index=pd.to_datetime(pt["valid_time"].values))
    df = pd.DataFrame(data)
    df.index = df.index.to_period("M").to_timestamp()
    df = df[~df.index.duplicated()].sort_index()
    df.index.name = "date"
    return df


def postprocess(df: pd.DataFrame) -> pd.DataFrame:
    # Moyennes mensuelles ERA5 : tp = cumul journalier moyen en m/jour
    df = (df * 1000.0).clip(lower=0)             # mm/jour
    df = df.mul(df.index.days_in_month, axis=0)  # mm/mois
    print("  cumul annuel moyen (mm/an) :")
    print(df[df.index.year < YEAR_END].resample("YS").sum().mean().round(0).to_string())
    return df.add_suffix("_Precip_mm_mois")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    client = get_client()
    paths = [download(client, range(YEAR_START, YEAR_END), range(1, 13), f"{YEAR_START}_{YEAR_END - 1}")]
    cur = download_current_year(client)
    if cur is not None:
        paths.append(cur)
    else:
        print(f"! Aucune donnée {YEAR_END} disponible : export de {YEAR_START}-{YEAR_END - 1} seulement")
    parts = [open_nc(p) for p in paths]
    var = pick_var(parts[0])
    ds = xr.concat([p[[var]] for p in parts], dim="valid_time").sortby("valid_time")

    df = postprocess(extract(ds))
    df.round(3).to_csv(OUT / CSV_NAME)
    print(df.round(2).head(3), "\n...\n", df.round(2).tail(3))
    print(f"✔ {len(df)} mois exportés -> {OUT / CSV_NAME}")


if __name__ == "__main__":
    main()
