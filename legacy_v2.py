from pathlib import Path
import os, json, calendar, random, zipfile, hashlib, traceback, shutil, gc
from datetime import datetime
from contextlib import ExitStack
from collections import defaultdict
import torch
from torch import nn
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.warp import transform, reproject, Resampling
from rasterio.transform import rowcol
import torch.nn.functional as F

HOME = Path.cwd()
RAW = HOME / "GoogleDriveDownload"
BASE = HOME / "Harbin_100m"
V2_DIR = None
OUT = HOME / "UrbanSnow_Study"
REFERENCE = HOME / "snow_reference.csv"
STAGES = ("ablation", "transfer", "reference", "fine", "dynamics")
CITIES = (
    "Harbin",
    "Dalian",
    "Qiqihar",
    "Daqing",
    "Jiamusi",
    "Mudanjiang",
    "Changchun",
    "Jilin",
    "Siping",
    "Shenyang",
    "Fushun",
    "Anshan",
)
EVAL_YEARS = (2023, 2024)
FINE_YEARS = tuple(range(2017, 2025))
FINE_CITIES = CITIES
MIN_WINS = 8
MIN_DATES = 30
MIN_AREA = 0.1
MIN_SNOW_DATES = 3
CUTOFF = 0.50
RUN_LENGTH = 3
DEPTH_CM = 1.0
DENSITY = [0, 0.1, 0.3, 0.6, 1.001]
SAVE_DAILY = True
EXTRA_YEARS = ()
RETRY_DAMAGED = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 32768
VARIANTS = (
    "full",
    "no_cnn",
    "no_modis",
    "no_snow_index",
    "no_lst",
    "no_memory",
    "no_process",
    "data_only",
    "no_v1",
    "no_age",
    "no_persistence",
    "no_update",
    "fixed_gate",
    "no_radiation",
    "no_built_paths",
)
torch.set_num_threads(min(4, os.cpu_count() or 1))
NA = -9999.0


def store(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    pd.DataFrame(df).to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf8")


def months(y):
    return [f"{y+int(m<5)}{m:02}" for m in (10, 11, 12, 1, 2, 3, 4)]


def dates(y):
    return [
        m + f"{i:02}"
        for m in months(y)
        for i in range(1, calendar.monthrange(int(m[:4]), int(m[4:]))[1] + 1)
    ]


def array(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)


def save_csv(rows, dest):
    pd.DataFrame(rows).to_csv(dest, index=False)


class Archive:
    def __init__(self, base, raw, run, use_modis):
        base = Path(base)
        self.raw = Path(raw)
        self.use = use_modis
        if run is None:
            options = sorted(
                x.parent
                for x in base.glob("run_*/Harbin100_report.zip")
                if (x.parent / "model.json").exists()
            )
            if not options:
                raise FileNotFoundError(
                    f"No completed V1 run under {base}. Set BASE or RUN."
                )
            run = options[-1]
        self.run = Path(run)
        print("Reading V1:", self.run, flush=True)
        self.cfg = json.loads((self.run / "model.json").read_text(encoding="utf-8-sig"))
        self.cache = base / "cache"
        self.years = sum((self.cfg[k] for k in ("train", "validation", "test")), [])
        if self.years != sorted(set(self.years)):
            raise ValueError("Require disjoint chronological winters")
        with rio.open(self.run / "static.tif") as ds:
            self.static = ds.read().astype("float32")
            self.mask = self.static[2] == 1
            self.n = ds.width
            self.aff = ds.transform
            self.crs = ds.crs
            if ds.width != ds.height or ds.res != (100, 100):
                raise ValueError("Expected square 100 m grid")
        self.ids = np.flatnonzero(self.mask)
        self.static[1, ~self.mask] = 0
        self.built = self.static[1].ravel()
        self.maps = {}
        self.qc = {}
        if self.use:
            r, c = np.indices(self.mask.shape)
            x, y = self.aff * (c + 0.5, r + 0.5)
            lon, lat = transform(self.crs, "EPSG:4326", x.ravel(), y.ravel())
            phi = np.deg2rad(lat)
            self.xy = 6371007.181 * np.deg2rad(lon) * np.cos(phi), 6371007.181 * phi
        missing = []
        for year in self.years:
            for m in months(year):
                paths = [self.cache / self.cfg["monthly_cache"][m]]
                if self.use:
                    paths += [
                        self.raw / f"Harbin_{s}_{m}.tif"
                        for s in ("MOD10A1", "MYD10A1", "MOD11A1", "MYD11A1")
                    ]
                missing.extend([str(p) for p in paths if not p.exists()])
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} inputs missing, first: {missing[0]}"
            )

    def modis(self, m, ids, days):
        out = np.zeros((len(days), len(ids), 8), dtype="float32")
        if not self.use:
            return out
        for j, s in enumerate(("MOD10A1", "MYD10A1", "MOD11A1", "MYD11A1")):
            with rio.open(self.raw / f"Harbin_{s}_{m}.tif") as ds:
                grid = (ds.transform, ds.width, ds.height)
                if grid not in self.maps:
                    if not np.isclose(
                        ds.res[0], 463.31271653 * (1 if j < 2 else 2), rtol=1e-4
                    ):
                        raise ValueError(f"Unexpected MODIS grid {ds.name}")
                    c, r = (~ds.transform) * self.xy
                    r = np.floor(r).astype(int)
                    c = np.floor(c).astype(int)
                    inside = (c >= 0) & (c < ds.width) & (r >= 0) & (r < ds.height)
                    if inside[self.ids].mean() < 0.98:
                        raise ValueError(f"MODIS registration check failed: {ds.name}")
                    self.maps[grid] = (
                        r.clip(0, ds.height - 1),
                        c.clip(0, ds.width - 1),
                        inside,
                    )
                r, c, inside = [a[ids] for a in self.maps[grid]]
                labels = {v: k for k, v in enumerate(ds.descriptions)}
                field, valid = (
                    ("NDSI_QAfiltered", "valid") if j < 2 else ("day_C", "day_valid")
                )
                data = ds.read(out_dtype="float32", masked=True).filled(np.nan)
                found = 0
                for i, d in enumerate(days):
                    a, b = d + "_" + field, d + "_" + valid
                    if a not in labels or b not in labels:
                        continue
                    found += 1
                    z = data[labels[a], r, c]
                    good = inside & (data[labels[b], r, c] == 1) & np.isfinite(z)
                    if j < 2:
                        good &= (z >= 0) & (z <= 100)
                        z = z / 100.0
                    else:
                        good &= (z >= -75) & (z <= 65)
                        z = z / 30.0
                    out[i, :, 2 * j] = np.where(good, z, 0)
                    out[i, :, 2 * j + 1] = good
                if found == 0:
                    raise ValueError(f"No recognised bands: {ds.name}")
                self.qc[m, s] = dict(
                    month=m,
                    sensor=s,
                    dates_found=found,
                    total_dates=len(days),
                    cells_sampled=len(ids),
                    available_fraction=float(out[:, :, 2 * j + 1].mean()),
                )
        return out

    def chunks(self, year, ids):
        path = self.run / str(year) / "prior.tif"
        with rio.open(path) as ds:
            if (ds.crs, ds.transform, ds.shape) != (
                self.crs,
                self.aff,
                self.mask.shape,
            ):
                raise ValueError(path)
            days = dates(year)
            if [x[:8] for x in ds.descriptions] != days:
                raise ValueError("V1 dates mismatch")
            offset = 0
            for m in months(year):
                current = [d for d in days if d.startswith(m)]
                n = len(current)
                with np.load(
                    self.cache / self.cfg["monthly_cache"][m], allow_pickle=False
                ) as dat:
                    met = dat["met"].reshape(n, 4, -1)[:, :3, ids].transpose(0, 2, 1)
                    y = dat["obs"].reshape(n, -1)[:, ids]
                    w = dat["support"].reshape(n, -1)[:, ids]
                prior = ds.read(list(range(offset + 1, offset + n + 1))).reshape(n, -1)[
                    :, ids
                ]
                offset += n
                if prior.min() < 0 or prior.max() > 1:
                    raise ValueError(f"Invalid V1 prior {m}")
                mod = self.modis(m, ids, current)
                block = np.concatenate(
                    [met, prior[:, :, None], mod, y[:, :, None], w[:, :, None]], axis=2
                )
                if not np.isfinite(block).all():
                    raise ValueError(f"Nonfinite inputs {m}")
                yield current, block


class Net(nn.Module):
    def __init__(self, variant="full"):
        super().__init__()
        self.variant = variant
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 5, 3, padding=1),
            nn.Tanh(),
        )
        self.gru = nn.GRUCell(5 + 8 + 9, 12)
        self.head = nn.Linear(12, 7)
        nn.init.normal_(self.head.weight, std=0.03)
        nn.init.zeros_(self.head.bias)

    def encode(self, static, ids):
        return self.cnn(static)[0].flatten(1).T[ids]

    def init(self, n):
        return (
            torch.zeros(n, 12, device=DEVICE),
            *[torch.zeros(n, device=DEVICE) for _ in range(4)],
        )

    def predict(self, features, state, z):
        hidden, store, last, age, prevq = state
        t, snow, rad, v1 = features[:, :4].unbind(1)
        history = age > 0
        mode = self.variant
        if mode in ("no_cnn", "no_built_paths"):
            z = z * 0
        if mode == "no_memory":
            hidden = hidden * 0
        if mode in ("no_v1", "data_only"):
            v1 = v1 * 0
        if mode == "no_radiation":
            rad = rad * 0
        if mode == "no_age":
            age = history.float()
        if mode == "no_persistence":
            last = last * 0
        if mode in ("no_process", "data_only"):
            store = store * 0
        mod = features[:, 4:12]
        if mode == "no_modis":
            mod = mod * 0
        if mode == "no_snow_index":
            mod = torch.cat([mod[:, :4] * 0, mod[:, 4:]], 1)
        if mode == "no_lst":
            mod = torch.cat([mod[:, :4], mod[:, 4:] * 0], 1)
        x = torch.stack(
            [
                t / 20,
                snow.clamp(0, 15) / 5,
                rad / 18,
                v1,
                last,
                age.clamp(max=20) / 10,
                prevq,
                store.clamp(max=60) / 25,
                history.float(),
            ],
            1,
        )
        h = self.gru(torch.cat([x, mod, z], 1), hidden)
        a, b, c, d, e, f, g = self.head(h).unbind(1)
        eta = 0.5 + 0.5 * torch.sigmoid(a + 1)
        ddf = 1 + 6 * torch.sigmoid(b + 0.3)
        k = 0.035 * torch.sigmoid(c - 0.5)
        scale = 1 + 10 * torch.sigmoid(d)
        accumulation = eta * snow.clamp(min=0)
        available = store + accumulation
        melt = torch.minimum(available, ddf * t.relu() + k * rad.relu() / 0.334)
        storage = available - melt
        physical = -torch.expm1(-storage / scale)
        process_share = torch.sigmoid(e - 1)
        expert = process_share * physical + (1 - process_share) * v1
        alpha = torch.where(
            history,
            torch.sigmoid(f + 0.55 * (age.clamp(max=10) - 3.5)),
            torch.ones_like(f),
        )
        if mode == "no_process":
            expert = v1
        if mode == "data_only":
            expert = torch.sigmoid(e)
        if mode == "no_v1":
            expert = physical
        if mode == "no_age":
            alpha = torch.where(history, torch.sigmoid(f), torch.ones_like(f))
        if mode == "no_persistence":
            alpha = torch.ones_like(f)
        if mode == "fixed_gate":
            alpha = torch.where(history, torch.full_like(f, 0.5), torch.ones_like(f))
        if mode in ("no_update", "no_process", "data_only"):
            g = torch.full_like(g, -100.0)
        pred = last + alpha * (expert - last)
        return pred, (
            h,
            storage,
            scale,
            torch.sigmoid(g),
            physical,
            alpha,
            accumulation,
            melt,
        )

    def observe(self, state, ctx, y, w):
        h, s, scale, gain, physical, alpha, addition, melt = ctx
        _, old, last, age, prevq = state
        valid = w > 0
        target = physical + gain * w * (y - physical)
        desired = -scale * torch.log1p(-target.clamp(0, 0.99999))
        change = torch.where(
            valid & ((target - physical).abs() > 1e-6),
            (desired - s).clamp(-3, 3),
            torch.zeros_like(s),
        )
        updated = (s + change).relu()
        nextstate = (
            h,
            updated,
            torch.where(valid, y, last),
            torch.where(
                valid, torch.ones_like(age), torch.where(age > 0, age + 1, age)
            ),
            torch.where(valid, w, prevq),
        )
        return nextstate, change, (updated - old - addition + melt - change).abs().max()


def seed_all(s):
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)


def train_model(arch, data, ids, seed, epochs, folder, variant):
    seed_all(seed)
    net = Net(variant).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.001)
    static = array(arch.static)[None]
    target_ids = torch.as_tensor(ids, device=DEVICE, dtype=torch.long)
    best = np.inf
    records = []
    path = folder / f"member_{seed}.pt"
    for epoch in range(epochs):
        for split in ["train", "validation"]:
            train = split == "train"
            net.train(train)
            years = list(arch.cfg[split])
            if train:
                random.shuffle(years)
            sse = weight = 0.0
            with torch.set_grad_enabled(train):
                for yr in years:
                    state = net.init(len(ids))
                    for block in data[yr]:
                        features = array(block)
                        z = net.encode(static, target_ids)
                        if train and random.random() < 0.2:
                            z = z * 0
                        hide = train and random.random() < 0.25
                        losses = []
                        ws = []
                        for step in features:
                            x = step[:, :12]
                            if hide:
                                x = torch.cat([x[:, :4], torch.zeros_like(x[:, 4:])], 1)
                            p, ctx = net.predict(x, state, z)
                            y, w = step[:, 12], step[:, 13]
                            losses.append(((p - y).square() * w).sum())
                            ws.append(w.sum())
                            state, _, _ = net.observe(state, ctx, y, w)
                        numerator = torch.stack(losses).sum()
                        den = torch.stack(ws).sum()
                        if train and den.item() > 0:
                            opt.zero_grad(set_to_none=True)
                            (numerator / den).backward()
                            nn.utils.clip_grad_norm_(
                                net.parameters(), 1.0, error_if_nonfinite=True
                            )
                            opt.step()
                        state = tuple(v.detach() for v in state)
                        sse += numerator.detach().item()
                        weight += den.item()
            if weight <= 0:
                raise ValueError(f"No {split} targets")
            score = 100 * np.sqrt(sse / weight)
            records.append(dict(seed=seed, epoch=epoch + 1, split=split, RMSE_pp=score))
            if not train and score < best:
                torch.save(net.state_dict(), path)
                best = score
        print(
            "Seed",
            seed,
            "epoch",
            epoch + 1,
            "validation RMSE (pp)",
            round(score, 3),
            flush=True,
        )
    net.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return net.eval(), records


def locate():
    candidates = [Path(V2_DIR)] if V2_DIR else sorted(BASE.glob("V2_*"), reverse=True)
    for folder in candidates:
        file = folder / "settings.json"
        if not file.exists():
            continue
        cfg = json.loads(file.read_text(encoding="utf-8-sig"))
        if all((folder / f"member_{seed}.pt").exists() for seed in cfg["seeds"]):
            break
    else:
        raise FileNotFoundError(
            f"No V2 model weights in {BASE}. Set V2_DIR to the local folder containing settings.json and member_*.pt. The small report lacks weights."
        )
    v1 = BASE / cfg["source"]
    params = json.loads((v1 / "model.json").read_text())["params"]
    keys = [
        "efficiency",
        "urban_accumulation_penalty",
        "ddf",
        "urban_melt_factor",
        "radiation_coefficient",
        "depletion_mm",
        "gain",
    ]
    if not cfg["MODIS"]:
        raise ValueError("This study expects the full MODIS-enabled V2.")
    assert all(
        cfg[x] == json.loads((v1 / "model.json").read_text())[x]
        for x in ("train", "validation", "test")
    )
    return folder, cfg, v1, [params[k] for k in keys]


def restore(folder, seeds, variant="full"):
    nets = []
    for seed in seeds:
        model = Net(variant).to(DEVICE)
        model.load_state_dict(
            torch.load(
                folder / f"member_{seed}.pt", map_location=DEVICE, weights_only=True
            )
        )
        nets.append(model.eval().requires_grad_(False))
    return nets


def physics(state, built, met, params):
    eta, penalty, ddf, urban, kappa, scale, gain = params
    addition = met[1] * eta * (1 - penalty * built)
    available = state + addition
    melt = np.minimum(
        available,
        ddf * (1 + urban * built) * np.maximum(0, met[0]) + kappa * met[2] / 0.334,
    )
    left = available - melt
    prior = -np.expm1(-left / scale)
    return prior, left


def adjust(prior, left, y, w, params):
    target = prior + params[-1] * w * (y - prior)
    desired = -params[-2] * np.log1p(-np.clip(target, 0, 0.99999))
    inc = np.where(
        (w > 0) & (np.abs(target - prior) > 1e-6), np.clip(desired - left, -3, 3), 0
    )
    return np.maximum(left + inc, 0)


def remove_built(data, params):
    result = {}
    for year, blocks in data.items():
        state = np.zeros(blocks[0].shape[1], dtype="float32")
        result[year] = []
        for block in blocks:
            b = block.copy()
            for step in b:
                prior, left = physics(state, 0, step.T, params)
                step[:, 3] = prior
                state = adjust(prior, left, step[:, 12], step[:, 13], params)
            result[year].append(b)
    return result


def errors(y, w, p):
    ok = w > 0
    e = (p[ok] - y[ok]).astype("float64")
    wt = w[ok].astype("float64")
    return dict(
        weight=wt.sum(),
        sse=(wt * e**2).sum(),
        sae=(wt * np.abs(e)).sum(),
        bias=(wt * e).sum(),
        n=int(ok.sum()),
    )


def scores(df, keys):
    if df.empty:
        return pd.DataFrame()
    g = df.groupby(keys, as_index=False)[["sse", "sae", "weight", "bias", "n"]].sum()
    w = g.weight.replace(0, np.nan)
    g["RMSE_pp"] = 100 * np.sqrt(g.sse / w)
    g["MAE_pp"] = 100 * g.sae / w
    g["bias_pp"] = 100 * g.bias / w
    return g


@torch.no_grad()
def ablation_scores(arch, models, variant, params):
    rows = []
    ids = arch.ids
    encoded = [
        m.encode(array(arch.static)[None], torch.as_tensor(ids, device=DEVICE))
        for m in models
    ]
    for year in arch.cfg["test"]:
        states = [m.init(len(ids)) for m in models]
        state = np.zeros(len(ids), "float32")
        for labels, b in arch.chunks(year, ids):
            if variant == "no_built_paths":
                for step in b:
                    prior, left = physics(state, 0, step.T, params)
                    step[:, 3] = prior
                    state = adjust(prior, left, step[:, 12], step[:, 13], params)
            for day, raw in zip(labels, b):
                step = array(raw)
                y, w = step[:, 12], step[:, 13]
                ps = []
                for j, m in enumerate(models):
                    p, ctx = m.predict(step[:, :12], states[j], encoded[j])
                    states[j], _, _ = m.observe(states[j], ctx, y, w)
                    ps.append(p)
                if raw[:, 13].sum() > 0:
                    pred = torch.stack(ps).mean(0).cpu().numpy()
                    rows.append(
                        dict(
                            variant=variant,
                            winter=year,
                            date=day,
                            **errors(raw[:, 12], raw[:, 13], pred),
                        )
                    )
    return rows


def ablations(v1, cfg, params):
    dest = OUT / "ablation"
    dest.mkdir(exist_ok=True)
    a = Archive(BASE, RAW / "Rooftop_Snow_NE_Harbin", v1, True)
    ids = np.asarray(cfg["sampled_flat_ids"])
    data = {}
    for y in cfg["train"] + cfg["validation"]:
        print("Harbin training data", y, flush=True)
        data[y] = [b for _, b in a.chunks(y, ids)]
    for variant in VARIANTS:
        folder = dest / variant
        folder.mkdir(exist_ok=True)
        if (folder / "test.csv").exists():
            continue
        print("Retraining", variant, flush=True)
        fit_data = remove_built(data, params) if variant == "no_built_paths" else data
        for seed in cfg["seeds"]:
            log = folder / f"history_{seed}.csv"
            if log.exists() and (folder / f"member_{seed}.pt").exists():
                continue
            net, history = train_model(
                a, fit_data, ids, seed, cfg["epochs"], folder, variant
            )
            store(history, log)
            del net
        models = restore(folder, cfg["seeds"], variant)
        daily = ablation_scores(a, models, variant, params)
        store(daily, folder / "test.csv")
        del models, fit_data
    allrows = pd.concat([pd.read_csv(dest / v / "test.csv") for v in VARIANTS])
    summary = pd.concat(
        [
            scores(allrows, ["winter", "variant"]),
            scores(allrows, ["variant"]).assign(winter="pooled"),
        ]
    )
    summary["delta_vs_full_pp"] = summary.RMSE_pp - summary.winter.map(
        summary[summary.variant == "full"].set_index("winter").RMSE_pp
    )
    store(summary, dest / "ablation_scores.csv")
    idx = allrows.pivot(index="date", columns="variant", values="sse")
    weights = allrows.pivot(index="date", columns="variant", values="weight")
    assert not idx.isna().any().any() and np.allclose(
        weights.values, weights[["full"]].values
    )
    rng = np.random.default_rng(42)
    boots = 0
    for yr in cfg["test"]:
        calendar_days = [int(z) for z in dates(yr)]
        n = len(calendar_days)
        table = idx.assign(support=weights["full"]).reindex(calendar_days, fill_value=0)
        start = rng.integers(0, n, (2000, (n + 13) // 14))
        positions = ((start[:, :, None] + np.arange(14)) % n).reshape(len(start), -1)[
            :, :n
        ]
        freq = np.zeros((len(start), n))
        np.add.at(freq, (np.arange(len(start))[:, None], positions), 1)
        boots += freq @ table.to_numpy()
    rmse = 100 * np.sqrt(boots[:, :-1] / boots[:, [-1]])
    delta = rmse - rmse[:, [list(idx.columns).index("full")]]
    intervals = pd.DataFrame(
        np.nanpercentile(delta, [2.5, 50, 97.5], axis=0).T,
        columns=["lower_pp", "median_pp", "upper_pp"],
    )
    intervals["variant"] = idx.columns
    store(intervals, dest / "ablation_intervals.csv")
    print(
        summary[summary.winter == "pooled"][["variant", "RMSE_pp", "delta_vs_full_pp"]]
    )


def read(ds, idx):
    return ds.read(idx, masked=True, out_dtype="float32").filled(np.nan)


def labels(ds):
    d = defaultdict(dict)
    for k, name in enumerate(ds.descriptions, 1):
        if name and name.startswith("NO_OBSERVATIONS"):
            continue
        day, field = name.split("_", 1)
        if field in d[day]:
            raise ValueError(f"Duplicate {name} in {ds.name}")
        d[day][field] = k
    return d


class Domain:
    def __init__(self, city, res):
        self.city = city
        self.res = res
        self.n = 24000 // res
        self.k = res // 10
        self.src = RAW / f"Rooftop_Snow_NE_{city}"
        with rio.open(self.path("WorldCover_2021")) as ds:
            assert (
                ds.res == (10, 10)
                and ds.crs.is_projected
                and ds.transform.e == -10
                and ds.transform.b == ds.transform.d == 0
            )
            self.crs = ds.crs
            i = (ds.height - 2400) // 2
            j = (ds.width - 2400) // 2
            if min(i, j) < 0:
                raise ValueError("Short WorldCover grid")
            self.fine = ds.transform * rio.Affine.translation(j, i)
            wc = read(ds, 1)[i : i + 2400, j : j + 2400]
        self.aff = self.fine * rio.Affine.scale(self.k, self.k)
        self.land = np.isin(wc, [10, 20, 30, 40, 50, 60, 70, 90, 95, 100])
        self.landfrac = self.blocks(self.land) / (self.k**2)
        self.mask = self.landfrac >= 0.5
        self.ids = np.flatnonzero(self.mask)
        if not len(self.ids):
            raise ValueError("No land cells")
        with rio.open(self.path("GHSL_built_surface_100m_2020")) as ds:
            b = read(ds, ds.descriptions.index("built_surface") + 1) / 10000
            built = self.warp(ds, b, 240, 10, Resampling.average).clip(0, 1)
        coarse = self.land.reshape(240, 10, 240, 10).mean((1, 3)).astype("float32")
        if not np.isfinite(built[coarse >= 0.5]).all():
            raise ValueError("Missing built fraction")
        self.static = np.stack(
            [coarse, np.where(coarse >= 0.5, built, 0), coarse >= 0.5]
        ).astype("float32")
        self.built = (
            F.interpolate(
                array(np.nan_to_num(built))[None, None],
                size=(self.n, self.n),
                mode="nearest-exact",
            )[0, 0]
            .cpu()
            .numpy()
        )
        r, c = np.unravel_index(self.ids, self.mask.shape)
        x, y = self.aff * (c + 0.5, r + 0.5)
        lon, lat = transform(self.crs, "EPSG:4326", x, y)
        phi = np.deg2rad(lat)
        self.xy = 6371007.181 * np.deg2rad(lon) * np.cos(phi), 6371007.181 * phi
        self.mapping = {}

    def path(self, name):
        return self.src / f"{self.city}_{name}.tif"

    def blocks(self, a):
        return a.reshape(self.n, self.k, self.n, self.k).sum((1, 3), dtype="float32")

    def warp(self, ds, a, n, k, method):
        b = np.full(a.shape[:-2] + (n, n), np.nan, "float32")
        reproject(
            a,
            b,
            src_transform=ds.transform,
            src_crs=ds.crs,
            src_nodata=np.nan,
            dst_transform=self.fine * rio.Affine.scale(k, k),
            dst_crs=self.crs,
            dst_nodata=np.nan,
            resampling=method,
        )
        return b

    def optical(self, ds, idx):
        v, c, nd = read(
            ds, [idx[f] for f in ("valid", "snow_candidate", "ndsi_x10000")]
        )
        src = np.where(
            (v == 1) & ((c == 0) | (c == 1)) & (np.abs(nd) <= 10000), c, 255
        ).astype("uint8")
        dest = np.full(self.land.shape, 255, "uint8")
        reproject(
            src,
            dest,
            src_transform=ds.transform,
            src_crs=ds.crs,
            src_nodata=255,
            dst_transform=self.fine,
            dst_crs=self.crs,
            dst_nodata=255,
            resampling=Resampling.nearest,
        )
        count = self.blocks(self.land & (dest < 2))
        frac = self.blocks(self.land & (dest == 1)) / np.maximum(1, count)
        w = count / np.maximum(1, self.landfrac * self.k**2)
        w[w < 0.5] = 0
        return frac[self.mask], w[self.mask]

    def mod(self, ds, idx, snow):
        key = (ds.transform, ds.shape)
        if key not in self.mapping:
            if not np.isclose(ds.res[0], 463.31271653 * (1 if snow else 2), rtol=1e-4):
                raise ValueError(ds.name)
            c, r = (~ds.transform) * self.xy
            c = np.floor(c).astype(int)
            r = np.floor(r).astype(int)
            inside = (c >= 0) & (r >= 0) & (c < ds.width) & (r < ds.height)
            if inside.mean() < 0.98:
                raise ValueError("MODIS footprint check failed")
            self.mapping[key] = (
                r.clip(0, ds.height - 1),
                c.clip(0, ds.width - 1),
                inside,
            )
        r, c, inside = self.mapping[key]
        fields = ["NDSI_QAfiltered", "valid"] if snow else ["day_C", "day_valid"]
        z, v = read(ds, [idx[k] for k in fields])[:, r, c]
        ok = (
            inside
            & (v == 1)
            & np.isfinite(z)
            & ((z >= 0) & (z <= 100) if snow else (z >= -75) & (z <= 65))
        )
        return np.where(ok, z / (100 if snow else 30), 0), ok


def stream(g, year, warnings):
    for m in months(year):
        print(g.city, g.res, m, flush=True)
        with ExitStack() as stack:
            datasets = {}
            for s in [
                "ERA5_daily",
                "S2_20m",
                "Landsat_30m",
                "MOD10A1",
                "MYD10A1",
                "MOD11A1",
                "MYD11A1",
            ]:
                try:
                    ds = stack.enter_context(rio.open(g.path(f"{s}_{m}")))
                    datasets[s] = (ds, labels(ds))
                except (OSError, rio.errors.RasterioIOError) as err:
                    if s not in ["S2_20m", "Landsat_30m"]:
                        raise
                    warnings.append(dict(date=m, sensor=s, error=str(err)))
            for day in [d for d in dates(year) if d.startswith(m)]:
                ds, meta = datasets["ERA5_daily"]
                raw = read(
                    ds,
                    [
                        meta[day][k]
                        for k in (
                            "air_C",
                            "snowfall_mm",
                            "SW_J_m2",
                            "n_state_hours",
                            "n_flux_hours",
                        )
                    ],
                )
                raw[:3, ~((raw[3] == 24) & (raw[4] == 24))] = np.nan
                met = g.warp(ds, raw[:3], g.n, g.k, Resampling.bilinear)[:, g.mask]
                if not np.isfinite(met).all():
                    missing = ~np.isfinite(met).all(axis=0)
                    good = np.isfinite(raw[:3]).all(axis=0)
                    rr, cc = np.where(good)
                    if len(rr) == 0:
                        raise ValueError("Entire forcing missing " + day)
                    xx, yy = g.xy
                    lat = yy[missing] / 6371007.181
                    lon = xx[missing] / (6371007.181 * np.cos(lat))
                    if ds.crs.to_epsg() != 4326:
                        raise ValueError("Unexpected forcing projection")
                    col, row = (~ds.transform) * (np.degrees(lon), np.degrees(lat))
                    ii = np.flatnonzero(missing)
                    for start in range(0, len(ii), 8192):
                        chunk = slice(start, start + 8192)
                        sq = (row[chunk, None] - rr - 0.5) ** 2 + (
                            col[chunk, None] - cc - 0.5
                        ) ** 2
                        if sq.min(axis=1).max() > 2.25:
                            raise ValueError("Meteorology too distant " + day)
                        pick = sq.argmin(axis=1)
                        met[:, ii[chunk]] = raw[:3, rr[pick], cc[pick]]
                    warnings.append(
                        dict(
                            date=day,
                            sensor="ERA5_nearest",
                            error=f"{len(ii)} land cells require coastal fallback",
                        )
                    )
                met[1:] = np.maximum(met[1:], 0)
                met[2] *= 1e-6
                x = np.zeros((len(g.ids), 12), "float32")
                x[:, :3] = met.T
                y = np.zeros(len(x), "float32")
                wt = y.copy()
                den = y.copy()
                for s in ["S2_20m", "Landsat_30m"]:
                    if s not in datasets:
                        continue
                    ds, ix = datasets[s]
                    if day not in ix:
                        continue
                    try:
                        v, w = g.optical(ds, ix[day])
                    except (OSError, rio.errors.RasterioIOError) as err:
                        warnings.append(dict(date=day, sensor=s, error=str(err)))
                        continue
                    y += v * w
                    den += w
                    wt = np.maximum(wt, w)
                for j, s in enumerate(["MOD10A1", "MYD10A1", "MOD11A1", "MYD11A1"]):
                    ds, ix = datasets[s]
                    if day in ix:
                        x[:, 4 + j * 2], x[:, 5 + j * 2] = g.mod(ds, ix[day], j < 2)
                yield day, x, y / np.maximum(den, 1e-6), wt


def geo(path, g, names, compact=False):
    f = rio.open(
        path,
        "w",
        driver="GTiff",
        width=g.n,
        height=g.n,
        count=len(names),
        dtype="uint16" if compact else "float32",
        nodata=65535 if compact else NA,
        transform=g.aff,
        crs=g.crs,
        compress="deflate",
        tiled=True,
        blockxsize=128,
        blockysize=128,
        predictor=2 if compact else 3,
        interleave="band",
        BIGTIFF="IF_SAFER",
    )
    f.descriptions = tuple(names)
    if compact:
        f.scales = (0.0001,) * len(names)
    return f


def write(f, g, i, values, compact=False):
    if compact:
        if not np.isfinite(values).all():
            raise ValueError("Non-finite score")
        a = np.full(g.mask.shape, 65535, "uint16")
        a.flat[g.ids] = np.rint(values.clip(0, 1) * 10000).astype("uint16")
    else:
        a = np.full(g.mask.shape, NA, "float32")
        a.flat[g.ids] = np.where(np.isfinite(values), values, NA)
    f.write(a, i)


class Season:
    def __init__(self, n):
        self.streak = np.zeros(n, "int16")
        self.dry = self.streak.copy()
        self.gone = self.streak.copy()
        self.first = self.streak.copy()
        self.last = self.first.copy()
        self.v = {
            k: np.zeros(n, "float32")
            for k in [
                "snow_days",
                "sum_score",
                "snowfall_mm",
                "accumulation_mm",
                "melt_mm",
                "correction_mm",
                "peak_storage_mm",
                "optical_days",
                "mean_spread",
            ]
        }

    def add(self, i, score, snow, acc, melt, inc, state, w, spread):
        cover = score >= CUTOFF
        self.streak = np.where(cover, self.streak + 1, 0)
        stable = self.streak >= RUN_LENGTH
        self.first[(self.first == 0) & stable] = i - RUN_LENGTH + 1
        self.last[stable] = i
        self.dry = np.where(cover, 0, self.dry + 1)
        self.gone[stable] = 0
        self.gone[(self.gone == 0) & (self.first > 0) & (self.dry >= RUN_LENGTH)] = (
            i - RUN_LENGTH + 1
        )
        self.v["snow_days"] += cover
        self.v["sum_score"] += score
        for name, value in [
            ("snowfall_mm", snow),
            ("accumulation_mm", acc),
            ("melt_mm", melt),
            ("correction_mm", inc),
            ("optical_days", w > 0),
            ("mean_spread", spread),
        ]:
            self.v[name] += value
        self.v["peak_storage_mm"] = np.maximum(self.v["peak_storage_mm"], state)

    def finish(self, n, state):
        v = self.v
        v["mean_spread"] /= n
        found = self.first > 0
        v["onset_day"] = np.where(found, self.first, np.nan)
        v["last_snow_day"] = np.where(found, self.last, np.nan)
        v["disappearance_day"] = np.where(self.gone > 0, self.gone, np.nan)
        v["season_span_days"] = np.where(found, self.last - self.first + 1, np.nan)
        v["left_censored"] = (self.first == 1).astype(float)
        v["right_censored"] = (found & (self.gone == 0)).astype(float)
        v["no_sustained_snow"] = (~found).astype(float)
        v["end_storage_mm"] = state
        v["closure_mm"] = (
            state - v["accumulation_mm"] + v["melt_mm"] - v["correction_mm"]
        )
        if np.max(np.abs(v["closure_mm"])) > 0.01:
            raise ArithmeticError("Seasonal budget closure failed")
        return v


def gradient(g, year, v):
    b = g.built[g.mask]
    weights = g.landfrac[g.mask].astype(float)
    rows = []
    for lo, hi in [(0, 1.001)] + list(zip(DENSITY[:-1], DENSITY[1:])):
        ok = (b >= lo) & (b < hi)
        if not ok.any():
            continue
        row = dict(
            city=g.city,
            resolution=g.res,
            winter=year,
            lower=lo,
            upper=min(hi, 1),
            cells=int(ok.sum()),
            area_km2=weights[ok].sum() * g.res**2 / 1e6,
        )
        for key, a in v.items():
            use = ok & np.isfinite(a)
            if key == "onset_day":
                use &= v["left_censored"] == 0
            if key == "season_span_days":
                use &= (v["left_censored"] + v["right_censored"]) == 0
            row[key] = np.average(a[use], weights=weights[use]) if use.any() else np.nan
            if key in ["onset_day", "disappearance_day", "season_span_days"]:
                row[key + "_cells"] = int(use.sum())
        rows.append(row)
    return rows


@torch.no_grad()
def simulate(g, year, models, params, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "DONE").is_file():
        return
    need = (4 * g.n * g.n * len(dates(year)) if SAVE_DAILY else 0) + 120 * g.n * g.n
    if shutil.disk_usage(dest).free < need + 200_000_000:
        raise OSError("Insufficient free disk space for the next city-winter")
    print("Starting", dest, flush=True)
    days = dates(year)
    n = len(g.ids)
    b = g.built[g.mask]
    static = array(g.static)[None]
    enc = []
    for model in models:
        a = model.cnn(static)
        if g.res != 100:
            a = F.interpolate(a, size=(g.n, g.n), mode="bilinear", align_corners=False)
        enc.append(a[0].flatten(1).T[torch.as_tensor(g.ids, device=DEVICE)])
    tiles = [slice(i, min(n, i + BATCH)) for i in range(0, n, BATCH)]
    states = [[model.init(k.stop - k.start) for model in models] for k in tiles]
    storage = np.zeros(n, "float32")
    previous = storage.copy()
    age = np.zeros(n, "int16")
    season = Season(n)
    log = []
    scores_daily = []
    warnings = []
    with ExitStack() as stack:
        if SAVE_DAILY:
            priorfile = stack.enter_context(
                geo(dest / "prior.tif", g, [d + "_prior" for d in days], True)
            )
            postfile = stack.enter_context(
                geo(dest / "analysis.tif", g, [d + "_analysis" for d in days], True)
            )
        for i, (day, x, y, w) in enumerate(stream(g, year, warnings), 1):
            if day != days[i - 1]:
                raise ValueError(day)
            v1, left = physics(storage, b, x.T, params)
            x[:, 3] = v1
            gated = np.where((age > 0) & (age <= 3), previous, v1)
            outputs = np.empty((7, n), "float32")
            for k, sl in enumerate(tiles):
                xx = array(x[sl])
                yy = array(y[sl])
                ww = array(w[sl])
                values = []
                for j, model in enumerate(models):
                    st = states[k][j]
                    pred, ctx = model.predict(xx, st, enc[j][sl])
                    new, inc, _ = model.observe(st, ctx, yy, ww)
                    states[k][j] = new
                    values.append(
                        torch.stack(
                            [
                                pred,
                                pred + ctx[3] * ww * (yy - pred),
                                ctx[6],
                                ctx[7],
                                inc,
                                new[1],
                            ]
                        )
                    )
                m = torch.stack(values)
                outputs[:6, sl] = m.mean(0).cpu().numpy()
                outputs[6, sl] = m[:, 0].std(0, unbiased=False).cpu().numpy()
            if not np.isfinite(outputs).all():
                raise ArithmeticError(day)
            p, analysis, acc, melt, inc, state, sd = outputs
            eligible = w > 0
            if eligible.any():
                for label, pred in [
                    ("V2", p),
                    ("V1", v1),
                    ("persistence", previous),
                    ("gap3", gated),
                ]:
                    scores_daily.append(
                        dict(
                            city=g.city,
                            winter=year,
                            date=day,
                            method=label,
                            **errors(y, w, pred),
                        )
                    )
            if SAVE_DAILY:
                write(priorfile, g, i, p, True)
                write(postfile, g, i, analysis, True)
            log.append(
                dict(
                    city=g.city,
                    winter=year,
                    date=day,
                    coverage=eligible.mean(),
                    candidate=(
                        float(np.average(y, weights=w)) if eligible.any() else np.nan
                    ),
                    prior=p.mean(),
                    analysis=analysis.mean(),
                    accumulation_mm=acc.mean(),
                    melt_mm=melt.mean(),
                    increment_mm=inc.mean(),
                    storage_mm=state.mean(),
                    spread=sd.mean(),
                )
            )
            season.add(i, analysis, x[:, 1], acc, melt, inc, state, w, sd)
            storage = adjust(v1, left, y, w, params)
            age = np.where(eligible, 1, np.where(age > 0, age + 1, 0))
            previous = np.where(eligible, y, previous)
    if len(log) != len(days) or not scores_daily:
        raise ValueError("Incomplete series or no optical targets")
    v = season.finish(len(days), state)
    v["built_fraction"] = b
    v["land_fraction"] = g.landfrac[g.mask]
    with geo(dest / "season.tif", g, list(v)) as ds:
        for i, a in enumerate(v.values(), 1):
            write(ds, g, i, a)
    store(log, dest / "daily.csv")
    store(scores_daily, dest / "terms.csv")
    store(gradient(g, year, v), dest / "density.csv")
    store(
        pd.DataFrame(warnings, columns=["date", "sensor", "error"]),
        dest / "input_errors.csv",
    )
    (dest / "DONE").write_text("complete", encoding="utf8")


def folder(city, res, year):
    return OUT / f"grid_{res}" / city / str(year)


def process(cities, res, years, models, params):
    for city in cities:
        if RETRY_DAMAGED:
            for y in years:
                d = folder(city, res, y)
                if (d / "DONE").exists() and len(pd.read_csv(d / "input_errors.csv")):
                    (d / "DONE").unlink()
        pending = [y for y in years if not (folder(city, res, y) / "DONE").exists()]
        if not pending:
            continue
        try:
            g = Domain(city, res)
            (OUT / f"failed_{city}_{res}_0.txt").unlink(missing_ok=True)
        except Exception:
            log_failure(city, res, 0)
            continue
        for year in pending:
            try:
                simulate(g, year, models, params, folder(city, res, year))
                (OUT / f"failed_{city}_{res}_{year}.txt").unlink(missing_ok=True)
            except Exception:
                log_failure(city, res, year)
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()


def log_failure(city, res, year):
    msg = traceback.format_exc()
    print(msg, flush=True)
    (OUT / f"failed_{city}_{res}_{year}.txt").write_text(msg, encoding="utf8")


def gate():
    rows = []
    terms = []
    for city in CITIES:
        for yr in EVAL_YEARS:
            path = folder(city, 100, yr)
            if not (path / "DONE").exists():
                continue
            d = pd.read_csv(path / "daily.csv")
            errors_df = pd.read_csv(path / "input_errors.csv")
            q = pd.read_csv(path / "terms.csv")
            terms.append(q)
            metrics = scores(q, ["method"]).set_index("method")
            observed = d.coverage >= MIN_AREA
            snowdays = int((observed & (d.candidate >= 0.05)).sum())
            row = dict(
                city=city,
                winter=yr,
                dates=int(observed.sum()),
                snow_candidate_dates=snowdays,
                read_errors=int((errors_df.sensor != "ERA5_nearest").sum()),
                coastal_fallback_days=int((errors_df.sensor == "ERA5_nearest").sum()),
            )
            for method in metrics.index:
                for k in ["RMSE_pp", "MAE_pp"]:
                    row[method + "_" + k] = float(metrics.loc[method, k])
            rows.append(row)
    if not rows:
        return False
    store(rows, OUT / "winter_scores.csv")
    allterms = pd.concat(terms)
    metrics = scores(allterms, ["city", "method"])
    store(metrics, OUT / "city_scores.csv")
    decisions = []
    for city in CITIES[1:]:
        data = [r for r in rows if r["city"] == city]
        complete = len(data) == len(EVAL_YEARS)
        enough = (
            complete
            and all(r["dates"] >= MIN_DATES for r in data)
            and sum(r["snow_candidate_dates"] for r in data) >= MIN_SNOW_DATES
        )
        lower = complete and all(
            r["V2_RMSE_pp"] < min(r["V1_RMSE_pp"], r["persistence_RMSE_pp"])
            for r in data
        )
        a = metrics[metrics.city == city].set_index("method")
        better_mae = complete and a.loc["V2", "MAE_pp"] < min(
            a.loc["V1", "MAE_pp"], a.loc["persistence", "MAE_pp"]
        )
        clean = complete and not any(r["read_errors"] for r in data)
        decisions.append(
            dict(
                city=city,
                complete=complete,
                coverage_ok=enough,
                lower_RMSE_each_winter=lower,
                lower_pooled_MAE=better_mae,
                no_read_errors=clean,
                passed=bool(enough and lower and better_mae and clean),
            )
        )
    store(decisions, OUT / "transfer_gate.csv")
    passed = [r["city"] for r in decisions if r["passed"]]
    global_ok = all(r["complete"] for r in decisions) and len(passed) >= MIN_WINS
    save_json(
        OUT / "decision.json",
        dict(passed_cities=passed, global_pass=global_ok, minimum=MIN_WINS),
    )
    print(
        "Spatial transfer gate:", len(passed), "of", len(decisions), "pass.", global_ok
    )
    return passed if global_ok else []


REF_COLUMNS = [
    "city",
    "station_id",
    "date",
    "latitude",
    "longitude",
    "snow_present",
    "snow_depth_cm",
    "source",
    "independent",
    "qc_pass",
]


def reference():
    store(pd.DataFrame(columns=REF_COLUMNS), OUT / "reference_template.csv")
    if not REFERENCE.is_file():
        for k in ["reference_matches", "reference_unmatched", "reference_scores"]:
            (OUT / (k + ".csv")).unlink(missing_ok=True)
        print(
            "No independent observations supplied. Reference evaluation pending:",
            REFERENCE,
        )
        return
    ref = pd.read_csv(REFERENCE, dtype=str, keep_default_na=False)
    if not set(REF_COLUMNS).issubset(ref):
        raise ValueError("Reference CSV requires " + str(REF_COLUMNS))
    ref = ref.fillna("")
    for k in REF_COLUMNS:
        ref[k] = ref[k].str.strip()
    ref["parsed"] = pd.to_datetime(ref.date, format="%Y-%m-%d", errors="coerce")
    dup = ref.duplicated(["city", "station_id", "date"], keep=False)
    results = []
    missed = []
    for i, r in ref.iterrows():
        record = r[REF_COLUMNS].to_dict()
        try:
            if dup[i]:
                raise ValueError("duplicate station and day")
            if r.city not in CITIES or not r.station_id or not r.source:
                raise ValueError("missing or unknown site metadata")
            if r.independent != "1" or r.qc_pass != "1":
                raise ValueError("unconfirmed independence or quality")
            if pd.isna(r.parsed) or 5 <= r.parsed.month <= 9:
                raise ValueError("invalid or out of winter")
            lat, lon = float(r.latitude), float(r.longitude)
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("invalid coordinates")
            if r.snow_present:
                if float(r.snow_present) not in [0, 1]:
                    raise ValueError("invalid binary label")
                truth = int(float(r.snow_present))
            else:
                depth = float(r.snow_depth_cm)
                if not 0 <= depth <= 1000:
                    raise ValueError("invalid depth")
                truth = int(depth >= DEPTH_CM)
            year = r.parsed.year - int(r.parsed.month < 5)
            day = r.parsed.strftime("%Y%m%d")
        except (ValueError, TypeError) as err:
            missed.append(dict(**record, reason=str(err)))
            continue
        for res in [100, 30]:
            f = folder(r.city, res, year)
            if not (f / "DONE").is_file() or not (f / "prior.tif").exists():
                missed.append(
                    dict(**record, resolution=res, reason="missing completed daily map")
                )
                continue
            with rio.open(f / "prior.tif") as ds:
                x, y = transform("EPSG:4326", ds.crs, [lon], [lat])
                rr, cc = ds.index(x[0], y[0])
                if not (0 <= rr < ds.height and 0 <= cc < ds.width):
                    missed.append(
                        dict(**record, resolution=res, reason="outside city window")
                    )
                    continue
                k = ds.descriptions.index(day + "_prior") + 1
                val = ds.read(k, window=rio.windows.Window(cc, rr, 1, 1))[0, 0]
                if val == ds.nodata:
                    missed.append(dict(**record, resolution=res, reason="masked cell"))
                    continue
                score = float(val * ds.scales[k])
                results.append(
                    dict(
                        **record,
                        winter=year,
                        resolution=res,
                        truth=truth,
                        prior=score,
                        predicted=int(score >= CUTOFF),
                    )
                )
    for name in ["reference_matches", "reference_unmatched", "reference_scores"]:
        (OUT / (name + ".csv")).unlink(missing_ok=True)
    if missed:
        store(missed, OUT / "reference_unmatched.csv")
    if not results:
        print("No eligible reference matches. Check reference_unmatched.csv.")
        return
    matches = pd.DataFrame(results)
    store(matches, OUT / "reference_matches.csv")

    def ratio(a, b):
        return a / b if b else np.nan

    summary = []
    for cols in [
        ["resolution"],
        ["resolution", "city"],
        ["resolution", "city", "winter"],
        ["resolution", "city", "station_id"],
    ]:
        for group, q in matches.groupby(cols):
            y = q.truth.to_numpy()
            z = q.predicted.to_numpy()
            tn, fp, fn, tp = np.bincount(y * 2 + z, minlength=4)
            keys = dict(zip(cols, group if isinstance(group, tuple) else [group]))
            summary.append(
                dict(
                    **keys,
                    level=cols[-1],
                    pairs=len(y),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    tn=tn,
                    precision=ratio(tp, tp + fp),
                    sensitivity=ratio(tp, tp + fn),
                    specificity=ratio(tn, tn + fp),
                    f1=ratio(2 * tp, 2 * tp + fp + fn),
                    CSI=ratio(tp, tp + fp + fn),
                    accuracy=(tp + tn) / len(y),
                    mean_squared_score=np.mean((q.prior - y) ** 2),
                )
            )
    store(summary, OUT / "reference_scores.csv")


def dynamics():
    tables = []
    errors = []
    for marker in OUT.glob("grid_*/*/*/DONE"):
        f = marker.parent
        tables.append(pd.read_csv(f / "density.csv"))
        err = pd.read_csv(f / "input_errors.csv")
        if len(err):
            errors.append(
                err.assign(city=f.parent.name, winter=f.name, grid=f.parent.parent.name)
            )
    if errors:
        store(pd.concat(errors), OUT / "read_failures.csv")
    else:
        (OUT / "read_failures.csv").unlink(missing_ok=True)
    if not tables:
        return
    q = pd.concat(tables, ignore_index=True)
    store(q, OUT / "urban_dynamics.csv")
    gradients = []
    for (city, res, yr), g in q.groupby(["city", "resolution", "winter"]):
        bins = g[~((g.lower == 0) & (g.upper == 1))]
        low = bins[bins.lower == 0]
        high = bins[bins.lower == DENSITY[-2]]
        if low.empty or high.empty:
            continue
        row = dict(
            city=city,
            resolution=res,
            winter=yr,
            low_km2=low.area_km2.iloc[0],
            high_km2=high.area_km2.iloc[0],
        )
        for var in [
            "snow_days",
            "onset_day",
            "disappearance_day",
            "accumulation_mm",
            "melt_mm",
            "correction_mm",
            "peak_storage_mm",
        ]:
            row[var + "_high_minus_low"] = high[var].iloc[0] - low[var].iloc[0]
        gradients.append(row)
    if gradients:
        store(gradients, OUT / "density_contrasts.csv")
    print(
        "Completed city-winters by resolution:",
        q.drop_duplicates(["city", "winter", "resolution"])
        .groupby("resolution")
        .size()
        .to_dict(),
    )


def report():
    path = OUT / "UrbanSnow_Study_report.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in OUT.rglob("*"):
            if (
                f.is_file()
                and f.suffix in (".csv", ".json", ".txt")
                and not f.name.startswith("reference_")
            ):
                z.write(f, f.relative_to(OUT))
        if (OUT / "reference_scores.csv").exists():
            frame = pd.read_csv(OUT / "reference_scores.csv")
            z.writestr(
                "reference_scores.csv",
                frame[frame.level != "station_id"]
                .drop(columns=["station_id"], errors="ignore")
                .to_csv(index=False),
            )
    failures = list(OUT.glob("failed_*.txt"))
    if failures:
        print("INCOMPLETE: inspect", len(failures), "failed_*.txt logs in", OUT)
    print("Summary archive:", path)
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folder2, cfg, v1, params = locate()
    print("V2 checkpoints:", folder2, "Device:", DEVICE, flush=True)
    spec = dict(
        version="study_1",
        source=str(folder2),
        weights={str(s): digest(folder2 / f"member_{s}.pt") for s in cfg["seeds"]},
        config=digest(folder2 / "settings.json"),
        v1=digest(v1 / "model.json"),
        raw=str(RAW),
        cities=CITIES,
        winters=EVAL_YEARS,
        min_wins=MIN_WINS,
        min_dates=MIN_DATES,
        min_area=MIN_AREA,
        min_snow=MIN_SNOW_DATES,
        cutoff=CUTOFF,
        run_length=RUN_LENGTH,
        density=DENSITY,
        depth_cm=DEPTH_CM,
        daily=SAVE_DAILY,
        variants=VARIANTS,
    )
    config = OUT / "protocol.json"
    if config.exists() and json.loads(config.read_text()) != json.loads(
        json.dumps(spec)
    ):
        raise ValueError(
            "Settings or frozen model changed. Use a new OUT folder to avoid mixing experiments."
        )
    save_json(config, spec)
    print("Stage selection", STAGES, flush=True)
    store(pd.DataFrame(columns=REF_COLUMNS), OUT / "reference_template.csv")
    try:
        nets = restore(folder2, cfg["seeds"])
        if not STAGES or set(STAGES) - {
            "ablation",
            "transfer",
            "fine",
            "dynamics",
            "reference",
        }:
            raise ValueError("Check STAGES")
        if "ablation" in STAGES:
            ablations(v1, cfg, params)
        if "transfer" in STAGES:
            process(
                CITIES,
                100,
                tuple(dict.fromkeys(EVAL_YEARS + EXTRA_YEARS)),
                nets,
                params,
            )
        if "transfer" in STAGES or "fine" in STAGES:
            allowed = gate()
            if "reference" in STAGES:
                reference()
            if "fine" in STAGES:
                if allowed:
                    selected = [c for c in FINE_CITIES if c == "Harbin" or c in allowed]
                    process(selected, 30, FINE_YEARS, nets, params)
                else:
                    print("30 m maps deferred. Review the 100 m results.")
        if "dynamics" in STAGES:
            dynamics()
        if "reference" in STAGES and ("fine" in STAGES or "transfer" not in STAGES):
            reference()
    finally:
        report()
    return OUT


if __name__ == "__main__":
    study_folder = main()
