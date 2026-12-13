import numpy as np
import polars as pl
from implicit.cpu.als import AlternatingLeastSquares
from scipy import sparse
from threadpoolctl import threadpool_limits

from .config import DAY, GROUP, HOUR, PAIR, SEED, THREADS, T, catalog, history


def fit_als(h):
    t = h * HOUR

    # Отбор зависит от всех прошлых событий. Состав проверочных запросов здесь не используется.
    z = (
        history.filter((T < t) & (T >= t - 7 * DAY))
        .select(
            *PAIR,
            (
                pl.when(pl.col("event_type") == "view")
                .then(1.0)
                .when(pl.col("event_type") == "favorite")
                .then(4.0)
                .otherwise(8.0)
                * (-(t - T) / (5 * DAY)).exp()
            )
            .cast(pl.Float32)
            .alias("w"),
        )
        .collect(engine="streaming")
    )
    common = z.group_by("item_id").len().filter(pl.col("len") >= 8).select("item_id")
    z = z.join(common, on="item_id", how="semi")
    us, r = np.unique(z["user_id"].to_numpy(), return_inverse=True)
    ids, i = np.unique(z["item_id"].to_numpy(), return_inverse=True)
    X = sparse.csr_matrix((z["w"].to_numpy(), (r, i)), shape=(len(us), len(ids)), dtype=np.float32)
    del z, r, i
    X.data = 1.0 + 12 * np.log1p(X.data)
    print("ALS", h, X.shape, X.nnz, flush=True)
    model = AlternatingLeastSquares(
        factors=24,
        regularization=0.18,
        iterations=4,
        random_state=SEED,
        num_threads=THREADS,
        use_cg=True,
    )
    with threadpool_limits(1, user_api="blas"):
        model.fit(X, show_progress=False)
    del X
    return us, ids, model


def groups_for(q, ids):
    groups = (
        pl.DataFrame({"item_id": ids})
        .with_row_index("idx")
        .lazy()
        .join(catalog.select("item_id", *GROUP), on="item_id")
        .join(q.select(GROUP).unique().lazy(), on=GROUP, how="semi")
        .collect(engine="streaming")
        .sort("item_id")
        .group_by(GROUP)
        .agg("idx")
    )
    eligible = {(m, r): np.asarray(rows, np.int32) for m, r, rows in groups.iter_rows()}
    return eligible


def retrieve(q, eligible, us, ids, model, blocked):
    blocks = []
    for m, r, qids, users in q.group_by(GROUP).agg("qid", "user_id").sort(GROUP).iter_rows():
        cols = eligible.get((m, r))
        if cols is None:
            continue
        users = np.asarray(users, np.int32)
        row = us.searchsorted(users)
        ok = (row < len(us)) & (us[np.minimum(row, len(us) - 1)] == users)
        row, qids = row[ok], np.asarray(qids, np.uint32)[ok]
        if len(row) == 0:
            continue
        mat = model.item_factors[cols]
        k = min(len(cols), 120)
        for start in range(0, len(row), 96):
            sl = slice(start, start + 96)
            scores = np.einsum("if,jf->ij", model.user_factors[row[sl]], mat)
            keep = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            blocks.append(
                pl.DataFrame(
                    {
                        "qid": np.repeat(qids[sl], k),
                        "item_id": ids[cols[keep.ravel()]],
                        "als": np.take_along_axis(scores, keep, axis=1).ravel(),
                    }
                )
            )
    empty = {"qid": pl.UInt32, "item_id": pl.Int32, "als": pl.Float32}
    found = pl.concat(blocks) if blocks else pl.DataFrame(schema=empty)
    out = (
        found.join(q.select("qid", "user_id", "anchor_item_id"), on="qid")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(blocked, on=PAIR, how="anti")
        .sort(["qid", "als", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("qid").alias("als_rank"))
        .filter(pl.col("als_rank") <= 100)
        .select("qid", "item_id", "als", "als_rank")
    )
    return out
