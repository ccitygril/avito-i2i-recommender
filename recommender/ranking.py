import numpy as np
import polars as pl

from .config import HOUR, THREADS, T, catalog, history
from .engine import COLS, engine_batch

RATES = {"cat": (0.135, 0.011), "lgb": (0.275, 0.021)}


def score_model(m, k, x):
    if k == "cat":
        raw = m.predict(x, prediction_type="RawFormulaVal", thread_count=THREADS)
    else:
        raw = m.predict(x, num_threads=THREADS, raw_score=True)
    # Коррекция после выборки отрицательных пар по двум разным ставкам.
    return (raw + np.log(np.where(x[:, COLS.index("personal_pos")] > 0, *RATES[k]))).astype(
        np.float32
    )


c = pl.col
keys = ["qid", "item_id"]
base = [
    "cat",
    "lgb",
    "known",
    "als_rank",
    "seq_rank",
    "personal_pos",
    "matching",
    "heat",
    "local_rank",
    "priority",
]


def profiles(h, q, d):
    t = h * HOUR
    age = (t - T) / HOUR
    hist = (
        history.filter((T < t) & (T >= t - 168 * HOUR))
        .join(q.select("user_id").unique().lazy(), on="user_id", how="semi")
        .select(
            "user_id",
            "item_id",
            "location_id",
            "microcat_id",
            "event_type",
            age.cast(pl.Float32).alias("age"),
        )
        .collect(engine="streaming")
        .sort("age", "item_id")
    )
    fav = c("event_type") == "favorite"
    msg = c("event_type") == "first_text_message"
    view = c("event_type") == "view"
    hist = hist.with_columns(
        ((1 + 3 * fav.cast(pl.Float32) + 7 * msg.cast(pl.Float32)) * (-c("age") / 24).exp()).alias(
            "wt"
        )
    )
    personal = hist.group_by("user_id").agg(
        *[
            c(k).filter(c("age") <= a).n_unique().alias(f"unique_{k}_{a}")
            for k in ["item_id", "location_id"]
            for a in [6, 24, 168]
        ],
        c("age").filter(fav).min().alias("since_fav"),
        c("age").filter(msg).min().alias("since_msg"),
        c("location_id").filter(fav).first().alias("fav_loc"),
        c("location_id").filter(msg).first().alias("msg_loc"),
        (view.sum() / (1 + c("item_id").filter(view).n_unique())).alias("repeat"),
        c("wt").sum().alias("total_w"),
    )
    loc = hist.group_by("user_id", "location_id").agg(c("wt").sum().alias("loc_w"))
    group = hist.group_by("user_id", "microcat_id").agg(c("wt").sum().alias("group_w"))
    items = hist.group_by("user_id", "item_id").agg(
        c("wt").sum().alias("item_w"), c("age").min().alias("last_seen")
    )
    meta = (
        catalog.select("item_id", "location_id")
        .join(d.select("item_id").unique().lazy(), on="item_id", how="semi")
        .collect(engine="streaming")
    )
    info = (
        d.select(*keys, "heat")
        .join(q.select("qid", "user_id", "microcat_id"), on="qid")
        .join(meta, on="item_id")
        .join(personal, on="user_id", how="left")
        .join(loc, on=["user_id", "location_id"], how="left")
        .join(group, on=["user_id", "microcat_id"], how="left")
        .join(items, on=["user_id", "item_id"], how="left")
        .with_columns(
            (c("loc_w") / c("total_w")).alias("location_affinity"),
            (c("group_w") / c("total_w")).alias("focus"),
            (c("location_id") == c("fav_loc")).alias("near_fav"),
            (c("location_id") == c("msg_loc")).alias("near_msg"),
            c("item_w").is_null().alias("novel"),
            (c("heat") - c("heat").filter(c("item_w").is_not_null()).mean().over("qid")).alias(
                "heat_gap"
            ),
        )
        .drop("fav_loc", "msg_loc", "location_id", "microcat_id", "user_id", "heat")
    )
    return info


def score_profile(h, model, q, short):
    d = short.select(*keys, *base).sort(keys)
    info = profiles(h, q, d)
    assert len(info) == len(d)
    d = d.join(info, on=keys, how="left", maintain_order="left", validate="1:1").with_columns(
        pl.col("known").cast(pl.Int8)
    )
    x = d.drop(keys).to_numpy().astype("f")
    raw = model.predict(x, raw_score=True, num_threads=4)
    blend = 0.8 * d["cat"].to_numpy() + 0.2 * d["lgb"].to_numpy() - 0.2 * d["known"].to_numpy()
    scores = 0.75 * blend + 0.25 * raw
    assert np.isfinite(scores).all()
    return (
        d.select(keys)
        .with_columns(pl.Series("score", scores))
        .sort(["qid", "score", "item_id"], descending=[False, True, False])
    )


def shortlist(models, lib, chunk, als):
    rows, items, x = engine_batch(lib, chunk, als)
    # Та же точность float32, что при подготовке обучающей выборки.
    x.view(np.uint32)[:] &= np.uint32(0xFFFFF000)
    assert np.isfinite(x).all()
    cat = score_model(models["cat"], "cat", x)
    df = pl.DataFrame(dict(qid=rows, item_id=items, cat=cat))
    short = (
        df.with_row_index("idx")
        .sort(["qid", "cat", "item_id"], descending=[False, True, False])
        .group_by("qid", maintain_order=True)
        .head(100)
    )
    sub = x[short["idx"].to_numpy()]
    second = score_model(models["lgb"], "lgb", sub)
    features = pl.DataFrame(sub, schema=COLS, orient="row")
    known = (features["views"] + features["favorites"]) > 0
    return (
        short.drop("idx")
        .with_columns(pl.Series("lgb", second), known.alias("known"))
        .hstack(features.select(base[3:]))
    ), len(rows)
