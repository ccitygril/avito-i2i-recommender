import argparse
import gc
from pathlib import Path
from tempfile import TemporaryDirectory

import catboost as cb
import lightgbm as lgb
import polars as pl

from recommender.als import fit_als, groups_for, retrieve
from recommender.checks import (
    invalid_items,
    validate_request_schema,
    validate_submission,
)
from recommender.config import DATA, GROUP, MODELS, catalog, history
from recommender.data import contacts, test_queries
from recommender.engine import compile_engine, start_engine
from recommender.ranking import score_profile, shortlist


def prepare(q, scratch):
    factors = fit_als(0)
    eligible = groups_for(q, factors[1])
    blocked = contacts(q, 0)
    for i, batch in enumerate(q.iter_slices(10000)):
        candidates = retrieve(batch, eligible, *factors, blocked)
        candidates.write_parquet(scratch / f"als_{i}.parquet")


def recommend(q, scratch, model_dir):
    models = {
        "cat": cb.CatBoostClassifier().load_model(str(model_dir / "cat.cbm")),
        "lgb": lgb.Booster(model_file=str(model_dir / "lgb.txt")),
    }
    profile = lgb.Booster(model_file=str(model_dir / "profile.txt"))
    lib = start_engine(compile_engine())
    parts = []
    try:
        lib.index_at(0)
        for i, batch in enumerate(q.iter_slices(10000)):
            als = pl.read_parquet(scratch / f"als_{i}.parquet")
            short = pl.concat(
                [shortlist(models, lib, chunk, als)[0] for chunk in batch.iter_slices(500)]
            )
            ranked = score_profile(0, profile, batch, short)
            pairs = ranked.join(batch.select("qid", "request_id"), on="qid", maintain_order="left")
            # Если объявление недоступно, его заменит следующее из сотни.
            bad = invalid_items(pairs.select("request_id", "item_id"), batch, catalog, history, 0)
            pairs = pairs.join(
                bad.select("request_id", "item_id"),
                on=["request_id", "item_id"],
                how="anti",
                maintain_order="left",
            )
            top = pairs.group_by("request_id", maintain_order=True).head(10)
            parts.append(
                top.group_by("request_id").agg(
                    pl.col("item_id").cast(pl.String).str.join(" ").alias("item_ids")
                )
            )
            print(f"{min(len(q), (i + 1) * 10000)}/{len(q)}", flush=True)
    finally:
        lib.release_all()
    return pl.concat(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    suffix = "_extra" if args.extra else ""
    requests = validate_request_schema(pl.read_parquet(DATA / f"requests{suffix}.parquet"))
    q = test_queries(requests).drop_nulls(GROUP).sort("request_id").with_row_index("qid")
    with TemporaryDirectory() as folder:
        scratch = Path(folder)
        prepare(q, scratch)
        gc.collect()
        lists = recommend(q, scratch, args.models)
    answer = requests.select("request_id").join(
        lists, on="request_id", how="left", validate="1:1", maintain_order="left"
    )
    validate_submission(answer, requests, catalog, history, 0)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"answer{suffix}.csv"
    temp = path.with_suffix(".tmp")
    answer.write_csv(temp, null_value="")
    if not args.extra and temp.stat().st_size > 5000000:
        raise ValueError("Файл больше 5 МБ")
    temp.replace(path)
    print(path)


if __name__ == "__main__":
    main()
