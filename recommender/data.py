import polars as pl

from .config import DAY, GROUP, HOUR, PAIR, T, catalog, history


def contacts(q, t, future=False):
    interval = ((T >= t) & (T < t + DAY)) if future else (T < t)
    return (
        history.filter(interval & (pl.col("event_type") == "first_text_message"))
        .join(q.select("user_id").unique().lazy(), on="user_id", how="semi")
        .select(PAIR)
        .unique()
        .collect(engine="streaming")
    )


def make_labels(q, t):
    future = contacts(q, t, True).join(contacts(q, t), on=PAIR, how="anti")
    items = (
        future.lazy()
        .join(catalog.select("item_id", *GROUP), on="item_id")
        .collect(engine="streaming")
    )
    return (
        q.join(items, on=["user_id", *GROUP])
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select("request_id", "item_id")
        .unique()
    )


def test_queries(test):
    keys = ["user_id", "anchor_item_id", "anchor_view_offset_us"]
    meta = (
        history.filter((T < 0) & (T >= -6 * HOUR) & (pl.col("event_type") == "view"))
        .select(
            "user_id",
            pl.col("item_id").alias("anchor_item_id"),
            T.alias("anchor_view_offset_us"),
            *GROUP,
            "location_id",
        )
        .join(test.select(keys).lazy(), on=keys, how="semi")
        .group_by(keys)
        .agg(pl.struct(*GROUP, "location_id").first().alias("meta"))
        .unnest("meta")
    )
    attrs = [*GROUP, "location_id"]
    return (
        test.lazy()
        .join(meta, on=keys, how="left")
        .join(
            catalog.select(pl.col("item_id").alias("anchor_item_id"), *attrs),
            on="anchor_item_id",
            how="left",
            suffix="_cat",
            validate="m:1",
        )
        .with_columns([pl.coalesce(k, k + "_cat").alias(k) for k in attrs])
        .select("request_id", *keys, *GROUP, pl.col("location_id").alias("anchor_location"))
        .collect(engine="streaming")
    )


def last_q(h):
    t = h * HOUR
    keys = ["user_id", *GROUP]
    q = (
        history.filter((T < t) & (T >= t - 6 * HOUR) & (pl.col("event_type") == "view"))
        .select("user_id", "item_id", T, *GROUP, "location_id")
        .drop_nulls(GROUP)
        .sort(["event_time_offset_us", "item_id"], descending=[True, False])
        .unique(subset=keys, keep="first", maintain_order=True)
        .rename(
            {
                "item_id": "anchor_item_id",
                "event_time_offset_us": "anchor_view_offset_us",
                "location_id": "anchor_location",
            }
        )
        .collect(engine="streaming")
        .sort(keys)
        .with_row_index("idx")
        .with_columns(pl.format("last_{}", pl.col("idx")).alias("request_id"))
        .drop("idx")
    )
    return q
