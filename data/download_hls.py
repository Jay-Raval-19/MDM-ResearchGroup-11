import argparse
import csv
import os
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rndvi.config import DATA_ROOT

BANDS_BY_SENSOR = {
    "L30": ["B02", "B03", "B04", "B05", "B06", "B07"],
    "S30": ["B02", "B03", "B04", "B8A", "B11", "B12"],
}
FMASK_BAD_BITS = (1, 2, 3, 4)
REFLECTANCE_FILL, FMASK_FILL = -9999, 255
TILE = 224

SITES = [
    ("amazon_forest", -3.10, -60.00), ("cerrado", -15.80, -47.90), ("iowa_crops", 42.00, -93.60),
    ("central_valley", 36.70, -119.80), ("sonoran_desert", 32.30, -112.90), ("saskatchewan", 52.10, -106.60),
    ("sahel_niger", 13.50, 2.10), ("kenya_savanna", -1.50, 35.10), ("nile_delta", 30.80, 31.00),
    ("netherlands", 52.30, 5.50), ("andalusia", 37.40, -5.90), ("ukraine_steppe", 49.00, 32.00),
    ("punjab", 30.90, 75.80), ("ganges_delta", 22.50, 89.50), ("mekong_delta", 10.30, 105.60),
    ("borneo", 1.00, 114.00), ("north_china_plain", 36.50, 116.50), ("siberian_taiga", 60.00, 100.00),
    ("wa_wheatbelt", -31.50, 117.50), ("central_australia", -25.00, 132.00), ("patagonia", -45.00, -70.00),
    ("lake_victoria_shore", -0.40, 32.60), ("creek_fire_scar", 37.20, -119.30), ("alps", 46.50, 9.80),
    ("pampas", -34.60, -60.90),
]

EXTRA_SITES = [
    ("kansas_wheat", 38.50, -98.50), ("illinois_corn", 40.50, -89.00), ("everglades", 25.90, -80.80),
    ("mississippi_delta", 32.80, -90.90), ("quebec_boreal", 50.50, -73.50), ("alaska_interior", 64.80, -147.70),
    ("phoenix_urban", 33.45, -112.07), ("oregon_forest", 44.20, -122.20), ("yucatan_forest", 19.60, -89.20),
    ("bajio_crops", 20.60, -101.20), ("chihuahuan_desert", 29.50, -104.50), ("great_salt_lake", 41.20, -112.60),
    ("alberta_prairie", 51.00, -112.50), ("hudson_bay_lowlands", 57.00, -92.50),
    ("atacama", -23.50, -69.50), ("altiplano", -17.50, -68.50), ("pantanal", -17.50, -57.00),
    ("mato_grosso_soy", -13.00, -56.00), ("llanos", 4.50, -71.50), ("chile_vineyards", -34.50, -71.00),
    ("rondonia_clearing", -10.00, -63.00), ("guiana_shield", 5.00, -58.50), ("ica_desert_farms", -14.10, -75.70),
    ("paris_basin", 48.80, 2.50), ("dehesa", 38.90, -6.30), ("po_valley", 45.20, 8.50),
    ("scottish_highlands", 57.00, -4.50), ("finland_boreal", 62.50, 26.50), ("hungarian_plain", 47.00, 20.00),
    ("danube_delta", 45.10, 29.30), ("thessaly", 39.60, 22.40), ("poland_crops", 52.00, 19.50),
    ("camargue", 43.50, 4.50), ("ireland_pasture", 53.00, -8.00), ("norway_mountains", 61.50, 7.50),
    ("congo_forest", 0.50, 20.00), ("ethiopian_highlands", 9.00, 38.70), ("okavango", -19.30, 22.80),
    ("namib", -24.50, 15.30), ("highveld_maize", -26.50, 28.00), ("madagascar_highlands", -19.00, 47.50),
    ("souss_valley", 30.40, -9.30), ("gezira", 14.30, 33.30), ("ghana_forest", 6.50, -2.00),
    ("serengeti", -2.50, 34.80), ("miombo", -14.50, 37.00), ("toshka", 22.60, 31.00), ("lake_chad", 13.30, 14.20),
    ("tibetan_plateau", 31.00, 91.00), ("gobi", 43.00, 105.00), ("kazakh_steppe", 50.50, 70.00),
    ("aral_sea", 45.00, 59.50), ("mesopotamia", 32.50, 44.50), ("saudi_pivots", 30.50, 38.00),
    ("deccan", 17.50, 76.50), ("sri_lanka_tea", 6.90, 80.80), ("sumatra_palm", 0.50, 101.50),
    ("java_rice", -7.00, 110.50), ("luzon_rice", 15.60, 120.90), ("kanto", 36.00, 139.80),
    ("heilongjiang", 46.50, 127.00), ("yunnan_karst", 24.00, 103.50), ("thai_central_plain", 14.50, 100.50),
    ("myanmar_dry_zone", 21.00, 95.50), ("nepal_himalaya", 28.00, 84.00), ("fergana", 40.50, 71.50),
    ("mongolia_steppe", 47.50, 106.50),
    ("canterbury", -43.60, 172.00), ("queensland_cane", -21.20, 149.00), ("tasmania_forest", -42.50, 146.50),
    ("png_highlands", -6.00, 145.00), ("murray_darling", -35.00, 145.50), ("great_sandy_desert", -20.00, 124.00),
    ("kangerlussuaq", 67.00, -50.70), ("lena_delta", 72.50, 126.50),
]
SITE_SETS = {"pilot": SITES, "global": SITES + EXTRA_SITES}


def granule_id(g) -> str:
    return g["umm"]["GranuleUR"]


def _doy(g) -> int:
    return int(granule_id(g).split(".")[3][4:7])


def growing_season_doy(lat: float) -> int | None:
    if lat > 15:
        return 196
    if lat < -15:
        return 15
    return None


def _month(gid: str) -> int:
    stamp = gid.split(".")[3]
    return (date(int(stamp[:4]), 1, 1) + timedelta(days=int(stamp[4:7]) - 1)).month


def pick_granules(results, n: int, lat: float, skip_ids=frozenset(), season: str = "growing"):
    target = growing_season_doy(lat)
    sign = -1 if season == "off" else 1
    def season_distance(g):
        if target is None:
            return 0
        d = abs(_doy(g) - target)
        return sign * min(d, 365 - d)
    chosen, months = [], {_month(gid) for gid in skip_ids}
    for g in sorted(results, key=lambda g: (season_distance(g), granule_id(g))):
        if granule_id(g) in skip_ids:
            continue
        month = _month(granule_id(g))
        if month not in months:
            chosen.append(g)
            months.add(month)
        if len(chosen) == n:
            break
    return chosen


def bad_mask(fmask: np.ndarray) -> np.ndarray:
    bad = fmask == FMASK_FILL
    for bit in FMASK_BAD_BITS:
        bad |= (fmask >> bit) & 1 == 1
    return bad


def cut_windows(files: dict, sensor: str, n_windows: int, rng, out_dir: Path, stem: str, max_bad: float):
    import rasterio
    from rasterio.warp import transform as warp
    from rasterio.windows import Window
    with rasterio.open(files["Fmask"]) as src:
        fmask, profile = src.read(1), src.profile
    bands = []
    for b in BANDS_BY_SENSOR[sensor]:
        with rasterio.open(files[b]) as src:
            bands.append(src.read(1))
    stack = np.stack(bands)
    bad = bad_mask(fmask) | (stack == REFLECTANCE_FILL).any(axis=0)
    H, W = fmask.shape
    rows = []
    for _ in range(n_windows * 20):
        if len(rows) == n_windows:
            break
        r, c = rng.integers(0, H - TILE), rng.integers(0, W - TILE)
        frac = bad[r:r + TILE, c:c + TILE].mean()
        if frac > max_bad or (stack[:, r:r + TILE, c:c + TILE] == REFLECTANCE_FILL).any():
            continue
        tile = stack[:, r:r + TILE, c:c + TILE]
        win_tf = rasterio.windows.transform(Window(c, r, TILE, TILE), profile["transform"])
        cx, cy = win_tf * (TILE / 2, TILE / 2)
        lon, lat = (v[0] for v in warp(profile["crs"], "EPSG:4326", [cx], [cy]))
        name = f"{stem}_{len(rows):02d}.tif"
        prof = {**profile, "count": 6, "dtype": "int16", "width": TILE, "height": TILE,
                "transform": win_tf, "nodata": REFLECTANCE_FILL, "driver": "GTiff"}
        prof.pop("blockxsize", None), prof.pop("blockysize", None), prof.pop("tiled", None)
        with rasterio.open(out_dir / name, "w", **prof) as dst:
            dst.write(tile.astype(np.int16))
        rows.append({"file": name, "bad_fraction": round(float(frac), 4), "lat": round(lat, 5),
                     "lon": round(lon, 5)})
    return rows


def main():
    ap = argparse.ArgumentParser(description="Download clean 224 x 224 HLS tiles for the experiments.")
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--granules-per-site", type=int, default=1)
    ap.add_argument("--windows-per-granule", type=int, default=20)
    ap.add_argument("--max-bad", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "hls" / "pilot")
    ap.add_argument("--dry-run", action="store_true", help="search and report only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--season", choices=["growing", "off"], default="growing",
                    help="growing: dates closest to mid-summer; off: farthest from it (cross-season test set)")
    ap.add_argument("--avoid", type=Path, nargs="*", default=[],
                    help="other manifests (e.g. the pilot's) whose granules and months to leave out")
    ap.add_argument("--sites", choices=list(SITE_SETS), default="pilot",
                    help="pilot: the 25 original sites; global: those plus 75 more (100 sites)")
    args = ap.parse_args()

    import earthaccess
    if not args.dry_run:
        earthaccess.login(strategy="netrc")
    args.out.mkdir(parents=True, exist_ok=True)
    scratch = args.out / "_granule_tmp"
    rng = np.random.default_rng(args.seed)
    manifest_path = args.out / "manifest.csv"
    new_file = not manifest_path.exists()
    done = {}
    if not new_file:
        for r in csv.DictReader(open(manifest_path)):
            done.setdefault(r["site"], set()).add(r["granule"])
    for m in args.avoid:
        for r in csv.DictReader(open(m)):
            done.setdefault(r["site"], set()).add(r["granule"])
    fields = ["file", "site", "sensor", "granule", "year", "doy", "lat", "lon", "bad_fraction"]

    with (open(os.devnull, "w") if args.dry_run else open(manifest_path, "a", newline="")) as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file and not args.dry_run:
            writer.writeheader()
        for site, lat, lon in SITE_SETS[args.sites]:
            max_cloud = 40 if abs(lat) < 10 else 10
            results = earthaccess.search_data(
                short_name=["HLSL30", "HLSS30"], version="2.0",
                bounding_box=(lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05),
                temporal=(f"{args.year}-01-01", f"{args.year}-12-31"), cloud_cover=(0, max_cloud), count=200)
            chosen = pick_granules(results, args.granules_per_site, lat, frozenset(done.get(site, ())))
            print(f"{site:22s} {len(results):4d} granules <= {max_cloud}% cloud; "
                  f"using {[granule_id(g) for g in chosen]}")
            if args.dry_run:
                continue
            for g in chosen:
                gid = granule_id(g)
                sensor, stamp = gid.split(".")[1], gid.split(".")[3]
                wanted = BANDS_BY_SENSOR[sensor] + ["Fmask"]
                links = [u for u in g.data_links() if any(u.endswith(f".{b}.tif") for b in wanted)]
                scratch.mkdir(exist_ok=True)
                paths = earthaccess.download(links, str(scratch))
                files = {b: next(p for p in map(str, paths) if p.endswith(f".{b}.tif")) for b in wanted}
                rows = cut_windows(files, sensor, args.windows_per_granule, rng, args.out,
                                   f"{site}_{sensor}_{stamp[:7]}", args.max_bad)
                for row in rows:
                    writer.writerow({**row, "site": site, "sensor": sensor, "granule": gid,
                                     "year": int(stamp[:4]), "doy": int(stamp[4:7])})
                fh.flush()
                shutil.rmtree(scratch, ignore_errors=True)
                print(f"   {gid}: kept {len(rows)} windows")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
