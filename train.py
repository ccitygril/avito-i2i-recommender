"""Обучение на последовательных суточных срезах и оценка на последних трёх днях."""

import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import catboost as cb
import lightgbm as lgb
import numpy as np
import polars as pl

from recommender.als import fit_als, groups_for, retrieve
from recommender.config import DAYS, HOUR, KEYS, REPORT, ROOT, SEED, THREADS
from recommender.data import contacts, last_q, make_labels
from recommender.engine import COLS, compile_engine, engine_batch, start_engine
from recommender.ranking import RATES, base, keys, profiles, score_profile, shortlist

OUTPUT = ROOT / "outputs" / "models"
DISC = 1.0 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0.0, DISC.cumsum()]


def prepare_day(h):
    queries = last_q(h)
    truth = make_labels(queries, h * HOUR).sort(KEYS)
    q = (
        queries.join(truth.select("request_id").unique(), on="request_id", how="semi")
        .sort("request_id")
        .with_row_index("qid")
    )
    labels = (
        truth.join(q.select("request_id", "qid"), on="request_id")
        .select(keys)
        .with_columns(pl.lit(1, dtype=pl.UInt8).alias("label"))
    )
    factors = fit_als(h)
    als = retrieve(q, groups_for(q, factors[1]), *factors, contacts(q, h * HOUR))
    return q, labels, als, len(queries)


def sample_day(lib, h, q, labels, als):
    parts = []
    for j, chunk in enumerate(q.iter_slices(500)):
        rows, items, x = engine_batch(lib, chunk, als)
        pairs = (
            pl.DataFrame({"qid": rows, "item_id": items})
            .join(labels, on=keys, how="left", maintain_order="left")
            .fill_null(0)
        )
        x.view(np.uint32)[:] &= np.uint32(0xFFFFF000)
        # Сохраняем все попадания. Для знакомых объявлений оставляем больше отрицательных примеров.
        rnd = np.random.default_rng(SEED - h + j * 1000).random(len(pairs))
        keep = (pairs["label"].to_numpy() > 0) | (
            rnd < np.where(x[:, COLS.index("personal_pos")] > 0, 0.32, 0.022)
        )
        parts.append(pairs.filter(keep).hstack(pl.DataFrame(x[keep], schema=COLS, orient="row")))
    return pl.concat(parts)


def train_profile(parts):
    data = pl.concat(parts)
    features = [k for k in data.columns if k not in keys + ["label"]]
    x = data.select(features).to_numpy().astype("f")
    dataset = lgb.Dataset(x, label=data["label"].to_numpy())
    return lgb.train(
        dict(
            objective="binary",
            num_leaves=15,
            learning_rate=0.06,
            min_data_in_leaf=150,
            num_threads=4,
            seed=42,
            verbosity=-1,
        ),
        dataset,
        num_boost_round=100,
    )


def evaluate(h, ranked, labels, n, total):
    hits = ranked.with_columns(pl.col("item_id").cum_count().over("qid").alias("pos")).join(
        labels, on=keys, how="semi"
    )
    ids = hits["qid"].to_numpy()
    pos = hits["pos"].to_numpy()
    mask = pos <= 10
    gain = (DISC[pos[mask] - 1] / IDEAL[np.minimum(n[ids[mask]], 10)]).sum()
    return {
        "cutoff_h": h,
        "positive": len(n),
        "ndcg10": gain / len(n),
        "ndcg_all": gain / total,
        "recall100": (1 / n[ids]).sum() / len(n),
    }


def matrix_for(hours, kind, scratch, counts):
    blocks = []
    for h in hours:
        d = pl.read_parquet(scratch / f"sample{h}.parquet")
        personal = d["personal_pos"].to_numpy() > 0
        rng = np.random.default_rng(SEED + 1701 - h + 671 * list(RATES).index(kind))
        share = np.where(personal, *RATES[kind]) / np.where(personal, 0.32, 0.022)
        use = (d["label"].to_numpy() == 1) | (rng.random(len(d)) < share)
        d = d.filter(use)
        w = 1 / IDEAL[np.minimum(counts[h][d["qid"].to_numpy()], 10)]
        blocks.append(
            (
                np.ascontiguousarray(d.select(COLS).to_numpy(), dtype=np.float32),
                d["label"].to_numpy(),
                w.astype(np.float32),
            )
        )
        del d
    return tuple(np.concatenate(x) for x in zip(*blocks))


def load_model(k, p):
    return (
        cb.CatBoostClassifier().load_model(str(p)) if k == "cat" else lgb.Booster(model_file=str(p))
    )


def train_model(hours, kind, scratch, counts):
    key = "_".join((str(hours[0]), str(hours[-1]), str(len(hours))))
    path = scratch / (kind + key + (".cbm" if kind == "cat" else ".txt"))
    if not path.exists():
        t0 = perf_counter()
        x, y, w = matrix_for(hours, kind, scratch, counts)
        print(
            f"{kind} • {hours[0]}…{hours[-1]} • {len(y):,} строк • {int(y.sum()):,} целей",
            flush=True,
        )
        temp = path.with_suffix(".part")
        if kind == "cat":
            mdl = cb.CatBoostClassifier(
                loss_function="Logloss",
                iterations=300,
                learning_rate=0.094,
                depth=7,
                l2_leaf_reg=3.5,
                random_seed=SEED,
                thread_count=THREADS,
                allow_writing_files=False,
                border_count=96,
            )
            mdl.fit(cb.Pool(x, label=y, weight=w, feature_names=COLS), verbose=100)
        else:
            samples = lgb.Dataset(x, label=y, weight=w, feature_name=COLS)
            params = dict(
                objective="binary",
                learning_rate=0.065,
                lambda_l2=3.0,
                num_leaves=21,
                min_data_in_leaf=96,
                feature_fraction=0.66,
                seed=SEED + 7,
                verbosity=-1,
                num_threads=THREADS,
                force_col_wise=True,
                max_bin=80,
            )
            mdl = lgb.train(params, samples, num_boost_round=170)
        mdl.save_model(str(temp))
        temp.replace(path)
        print("Обучено за", round(perf_counter() - t0, 1), "с", flush=True)
    return load_model(kind, path)


def fit_stage(hours, scratch, counts):
    models = {}
    for k in RATES:
        models[k] = train_model(hours, k, scratch, counts)
        gc.collect()
    return models


def train(scratch):
    counts = {}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for h in DAYS:
        q, labels, als, total = prepare_day(h)
        counts[h] = np.bincount(labels["qid"].to_numpy(), minlength=len(q))
        q.write_parquet(scratch / f"q{h}.parquet")
        labels.write_parquet(scratch / f"y{h}.parquet")
        als.write_parquet(scratch / f"als{h}.parquet")
        (scratch / f"total{h}").write_text(str(total))
    lib = start_engine(compile_engine())
    oof = []
    report = []
    try:
        for i, h in enumerate(DAYS):
            q = pl.read_parquet(scratch / f"q{h}.parquet")
            labels = pl.read_parquet(scratch / f"y{h}.parquet")
            als = pl.read_parquet(scratch / f"als{h}.parquet")
            total = int((scratch / f"total{h}").read_text())
            lib.index_at(h * 3600)
            sample_day(lib, h, q, labels, als).write_parquet(scratch / f"sample{h}.parquet")
            if h in (-168, -72):
                assert DAYS[i - 1] + 24 <= h
                models = fit_stage(DAYS[:i], scratch, counts)
            if h not in (-168, -144, *REPORT):
                continue
            short = pl.concat(
                [shortlist(models, lib, batch, als)[0] for batch in q.iter_slices(500)]
            )
            if h in (-168, -144):
                # Второй этап учится только на прогнозах моделей, обученных на более ранних днях.
                d = short.select(*keys, *base).sort(keys)
                info = profiles(h, q, d)
                d = d.join(labels, on=keys, how="left", maintain_order="left").with_columns(
                    pl.col("label").fill_null(0), pl.col("known").cast(pl.Int8)
                )
                oof.append(d.join(info, on=keys, how="left", maintain_order="left"))
                if h == -144:
                    profile = train_profile(oof)
                    profile.save_model(str(OUTPUT / "profile.txt"))
                    oof.clear()
            else:
                ranked = score_profile(h, profile, q, short)
                row = evaluate(h, ranked, labels, counts[h], total)
                print(row)
                report.append(row)
    finally:
        lib.release_all()
    pl.DataFrame(report).write_csv(OUTPUT.parent / "validation.csv")
    models = fit_stage(DAYS, scratch, counts)
    models["cat"].save_model(str(OUTPUT / "cat.cbm"))
    models["lgb"].save_model(str(OUTPUT / "lgb.txt"))


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        train(Path(folder))
