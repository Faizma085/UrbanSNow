from pathlib import Path
import calendar
import datetime as dt
import json
import shutil
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

HOME = Path.cwd()
STUDY = HOME / "UrbanSnow_Regional_2017_2025"
ROOT = HOME / "UrbanSnow_Regional_2017_2025" / "reference_audit"
CITIES = ("Harbin", "Dalian", "Qiqihar", "Daqing", "Jiamusi", "Mudanjiang",
          "Changchun", "Jilin", "Siping", "Shenyang", "Fushun", "Anshan")
WINTERS = tuple(range(2017, 2025))
NEARBY_KM = 50
DEPTH_CM = 1.0
NOAA = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
REF_COLS = ["city", "station_id", "date", "latitude", "longitude",
            "snow_present", "snow_depth_cm", "source", "independent", "qc_pass"]
INV_COLS = ["station_id", "latitude", "longitude", "first_year", "last_year"]
NEAR_COLS = ["city", "winter", *INV_COLS, "station_name", "elevation_m",
             "distance_outside_grid_km", "inside_grid", "row", "col",
             "inventory_overlaps_winter", "active_land_cell"]
OBS_COLS = ["station_id", "date", "winter", "snow_depth_mm",
            "measurement_flag", "quality_flag", "source_flag", "qc_pass"]
CAND_COLS = REF_COLS + ["winter", "station_name", "measurement_flag", "quality_flag",
                        "source_flag", "row", "col"]
ERR_COLS = ["stage", "item", "error"]


def csv_out(rows, columns, path):
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def fetch(relative, cache):
    target = cache / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size:
        return target
    temp = target.with_name(target.name + ".part")
    error = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(NOAA + relative,
                                             headers={"User-Agent": "UrbanSnow research audit"})
            with urllib.request.urlopen(request, timeout=60) as response:
                with temp.open("wb") as file:
                    shutil.copyfileobj(response, file, length=1024*1024)
                size = response.headers.get("Content-Length")
                if size and temp.stat().st_size != int(size):
                    raise IOError("Incomplete transfer")
            if not temp.stat().st_size:
                raise IOError("Empty response")
            with temp.open("rb") as f:
                lead = f.read(256).lstrip().lower()
            if lead.startswith((b"<html", b"<!doctype", b"<?xml")):
                raise IOError("Server returned markup rather than the data file")
            temp.replace(target)
            return target
        except Exception as exc:
            error = exc
            temp.unlink(missing_ok=True)
            if attempt < 2:
                time.sleep(2**attempt)
    raise RuntimeError(f"Could not download {NOAA + relative}: {error}")


def parse_inventory(path):
    out = []
    with path.open(encoding="ascii", errors="replace") as f:
        for line in f:
            if len(line) < 45 or line[31:35] != "SNWD":
                continue
            try:
                lat = float(line[12:20])
                lon = float(line[21:30])
                first = int(line[36:40])
                last = int(line[41:45])
            except ValueError:
                continue
            if 35 <= lat <= 58 and 110 <= lon <= 140:
                out.append((line[:11], lat, lon, first, last))
    return pd.DataFrame(out, columns=INV_COLS).drop_duplicates("station_id")


def parse_stations(path):
    result = {}
    with path.open(encoding="ascii", errors="replace") as f:
        for line in f:
            if len(line) < 71:
                continue
            try:
                elevation = float(line[31:37])
            except ValueError:
                elevation = np.nan
            result[line[:11]] = (line[41:71].strip(), elevation)
    return result


def winter_id(date):
    if date.month >= 10:
        return date.year
    if date.month <= 4:
        return date.year - 1
    return None


def read_snwd(path, station_id):
    rows = []
    with path.open(encoding="ascii", errors="replace") as f:
        for line in f:
            if len(line.rstrip("\r\n")) < 269 or line[:11] != station_id or line[17:21] != "SNWD":
                continue
            try:
                year, month = int(line[11:15]), int(line[15:17])
                n = calendar.monthrange(year, month)[1]
            except ValueError:
                continue
            for day in range(1, n+1):
                date = dt.date(year, month, day)
                winter = winter_id(date)
                if winter not in WINTERS:
                    continue
                j = 21 + 8*(day-1)
                try:
                    value = int(line[j:j+5])
                except ValueError:
                    continue
                m, q, s = [line[k].strip() for k in (j+5, j+6, j+7)]
                good = int(0 <= value <= 10000 and q == "" and m != "P" and s != "")
                rows.append(dict(station_id=station_id, date=date.isoformat(),
                                 winter=winter, snow_depth_mm=value,
                                 measurement_flag=m, quality_flag=q, source_flag=s,
                                 qc_pass=good))
    result = pd.DataFrame(rows, columns=OBS_COLS)
    if len(result):
        result.loc[result.duplicated(["station_id", "date"], keep=False), "qc_pass"] = 0
    return result


def raster_path(city, winter):
    return STUDY / "regional_100m" / city / str(winter) / "prior.tif"


def good_pixel(ds, band, row, col):
    v = ds.read(band, window=Window(col, row, 1, 1), masked=True)[0, 0]
    return not np.ma.is_masked(v) and np.isfinite(float(v))


def locate(inv, meta, errors):
    near = []
    for city in CITIES:
        for winter in WINTERS:
            p = raster_path(city, winter)
            if not p.exists() or not (p.parent / "DONE.json").exists():
                errors.append(dict(stage="map", item=f"{city}/{winter}",
                                   error="Completed 100 m prior.tif or DONE marker missing"))
                continue
            try:
                with rasterio.open(p) as ds:
                    if not ds.crs or not ds.crs.is_projected:
                        raise ValueError("Expected the original projected 100 m grid")
                    if ds.crs.linear_units not in ("metre", "meter", "metres", "meters", "m"):
                        raise ValueError("Expected a grid measured in metres")
                    if inv.empty:
                        continue
                    xx, yy = transform("EPSG:4326", ds.crs, inv.longitude.tolist(),
                                       inv.latitude.tolist())
                    for rec, x, y in zip(inv.to_dict("records"), xx, yy):
                        if not np.isfinite(x) or not np.isfinite(y):
                            continue
                        b = ds.bounds
                        dist = np.hypot(max(b.left-x, 0, x-b.right),
                                        max(b.bottom-y, 0, y-b.top))/1000
                        if dist > NEARBY_KM:
                            continue
                        r, c = ds.index(x, y)
                        inside = 0 <= r < ds.height and 0 <= c < ds.width
                        name, elevation = meta.get(rec["station_id"], ("", np.nan))
                        overlap = rec["first_year"] <= winter+1 and rec["last_year"] >= winter
                        active = bool(inside and good_pixel(ds, 1, r, c))
                        near.append(dict(city=city, winter=winter, **rec, station_name=name,
                                         elevation_m=elevation,
                                         distance_outside_grid_km=float(dist),
                                         inside_grid=int(inside), row=int(r), col=int(c),
                                         inventory_overlaps_winter=int(overlap),
                                         active_land_cell=int(active)))
            except Exception as exc:
                errors.append(dict(stage="map", item=f"{city}/{winter}", error=str(exc)))
    return pd.DataFrame(near, columns=NEAR_COLS)


def match_candidates(near, obs, errors):
    records = []
    eligible = near[(near.active_land_cell == 1) & (near.inventory_overlaps_winter == 1)]
    for (city, winter), cells in eligible.groupby(["city", "winter"]):
        try:
            with rasterio.open(raster_path(city, winter)) as ds:
                bands = {name: i for i, name in enumerate(ds.descriptions, 1) if name}
                for s in cells.itertuples(index=False):
                    q = obs[(obs.station_id == s.station_id) & (obs.winter == winter)
                            & (obs.qc_pass == 1)]
                    for a in q.itertuples(index=False):
                        key = a.date.replace("-", "") + "_prior"
                        band = bands.get(key)
                        if band is None:
                            errors.append(dict(stage="date_match", item=f"{city}/{a.date}",
                                               error="Daily prior band absent"))
                            continue
                        if not good_pixel(ds, band, s.row, s.col):
                            continue
                        depth = a.snow_depth_mm / 10.0
                        records.append(dict(
                            city=city, station_id=s.station_id, date=a.date,
                            latitude=s.latitude, longitude=s.longitude,
                            snow_present=int(depth >= DEPTH_CM), snow_depth_cm=depth,
                            source="NOAA GHCN-Daily SNWD (source flag " + a.source_flag + ")",
                            independent=0, qc_pass=1, winter=int(winter),
                            station_name=s.station_name, measurement_flag=a.measurement_flag,
                            quality_flag=a.quality_flag, source_flag=a.source_flag,
                            row=s.row, col=s.col))
        except Exception as exc:
            errors.append(dict(stage="daily_match", item=f"{city}/{winter}", error=str(exc)))
    return pd.DataFrame(records, columns=CAND_COLS)


def summarize(near, obs, candidates, errors):
    result = []
    for city in CITIES:
        for winter in WINTERS:
            n = near[(near.city == city) & (near.winter == winter)]
            period = n[n.inventory_overlaps_winter == 1]
            inside = period[period.inside_grid == 1]
            land = inside[inside.active_land_cell == 1]
            o = obs[(obs.station_id.isin(period.station_id)) & (obs.winter == winter)]
            q = candidates[(candidates.city == city) & (candidates.winter == winter)]
            issue = any(e["stage"] == "map" and e["item"] == f"{city}/{winter}" for e in errors)
            result.append(dict(
                city=city, winter=winter, map_available=int(not issue),
                nearby_snwd_stations=n.station_id.nunique(),
                nearby_inventory_overlap=period.station_id.nunique(),
                inside_grid_inventory_overlap=inside.station_id.nunique(),
                active_land_inventory_overlap=land.station_id.nunique(),
                nearby_qa_valid_station_days=int((o.qc_pass == 1).sum()),
                matched_stations=q.station_id.nunique(),
                matched_station_days=len(q),
                snow_present_days=int((q.snow_present == 1).sum()),
                snow_absent_days=int((q.snow_present == 0).sum())))
    return pd.DataFrame(result)


def run():
    if not HOME.exists():
        raise FileNotFoundError(f"Data drive not mounted: {HOME}")
    ROOT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "noaa_cache"
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = ROOT / ("run_" + stamp)
    output.mkdir()
    errors = []
    status = "complete"
    inv = pd.DataFrame(columns=INV_COLS)
    near = pd.DataFrame(columns=NEAR_COLS)
    obs = pd.DataFrame(columns=OBS_COLS)
    candidates = pd.DataFrame(columns=CAND_COLS)
    print("Station inventory from NOAA; this can take several minutes.", flush=True)
    try:
        inv = parse_inventory(fetch("ghcnd-inventory.txt", cache))
        if inv.empty:
            raise RuntimeError("No Northeast China SNWD inventory records parsed; check the cached inventory.")
        meta = parse_stations(fetch("ghcnd-stations.txt", cache))
        if not meta:
            raise RuntimeError("Station metadata did not parse; check the cached station file.")
        try:
            version = fetch("ghcnd-version.txt", cache).read_text(encoding="ascii", errors="replace").strip()
        except Exception as exc:
            version = "Unavailable"
            errors.append(dict(stage="version", item="ghcnd-version.txt", error=str(exc)))
        (output / "noaa_version.txt").write_text(version, encoding="utf8")
        near = locate(inv, meta, errors)
        available = near[near.inventory_overlaps_winter == 1]
        station_ids = sorted(available.station_id.unique())
        print(f"{len(station_ids)} nearby station IDs with inventory overlap.", flush=True)
        tables = []
        for i, station in enumerate(station_ids, 1):
            print(f"Station {i}/{len(station_ids)}: {station}", flush=True)
            try:
                tables.append(read_snwd(fetch(f"all/{station}.dly", cache), station))
            except Exception as exc:
                errors.append(dict(stage="station_download", item=station, error=str(exc)))
        if tables:
            obs = pd.concat(tables, ignore_index=True)
        candidates = match_candidates(near, obs, errors)
    except Exception as exc:
        status = "incomplete"
        errors.append(dict(stage="inventory", item="NOAA", error=str(exc)))
    if errors and status == "complete":
        status = "completed_with_warnings"
    summary = summarize(near, obs, candidates, errors)
    if any(e["stage"] == "inventory" for e in errors):
        summary.loc[:, [c for c in summary if c not in ("city", "winter")]] = np.nan
    tables = {
        "regional_snwd_inventory.csv": inv,
        "nearby_station_inventory.csv": near,
        "station_day_observations.csv": obs,
        "reference_candidates.csv": candidates,
        "city_coverage.csv": summary,
        "errors.csv": pd.DataFrame(errors, columns=ERR_COLS),
    }
    for name, frame in tables.items():
        frame.to_csv(output / name, index=False, encoding="utf-8-sig")
    candidates[REF_COLS].to_csv(output / "snow_reference_UNCONFIRMED.csv",
                                index=False, encoding="utf-8-sig")
    info = dict(status=status, source=NOAA, retrieval_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                winters=list(WINTERS), nearby_km=NEARBY_KM, depth_cm=DEPTH_CM,
                regional_inventory_stations=int(inv.station_id.nunique()),
                nearby_stations=int(near.station_id.nunique()),
                candidate_station_days=len(candidates),
                candidate_stations=int(candidates.station_id.nunique()),
                candidate_city_count=int(candidates.city.nunique()),
                independence_confirmed=False, error_count=len(errors))
    (output / "status.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    bundle = ROOT / "UrbanSnow_Reference_Audit_report.zip"
    temp = bundle.with_suffix(".partial")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.iterdir()):
            if path.is_file():
                z.write(path, path.name)
    temp.replace(bundle)
    print(summary.to_string(index=False))
    print(json.dumps(info, indent=2))
    print("Report to upload:", bundle)
    print("No model maps/checkpoints were changed. Candidate records still require provenance and date review.")
    return bundle


if __name__ == "__main__":
    run()
