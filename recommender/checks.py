import polars as pl

GROUP = ["microcat_id", "region_id"]
TIME = "event_time_offset_us"
DAY = 86400000000


def validate_request_schema(df):
    for k in ["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]:
        if k not in df.columns or df[k].null_count():
            raise ValueError(k)
        if k != "request_id" and not df.schema[k].is_integer():
            raise TypeError(k)
    if df["request_id"].n_unique() != len(df):
        raise ValueError("duplicate request")
    return df


def lazy(df):
    return df.lazy() if isinstance(df, pl.DataFrame) else df


def metadata(requests, catalog, history, cutoff):
    keys = ["user_id", "anchor_item_id", "anchor_view_offset_us"]
    if (requests["anchor_view_offset_us"] >= cutoff).any():
        raise ValueError("anchor time")
    views = (
        lazy(history)
        .filter((pl.col("event_type") == "view") & (pl.col(TIME) < cutoff))
        .select("user_id", pl.col("item_id").alias(keys[1]), pl.col(TIME).alias(keys[2]), *GROUP)
        .join(requests.select(keys).lazy(), on=keys, how="semi")
        .unique(keys)
    )
    cat = lazy(catalog).select(pl.col("item_id").alias(keys[1]), *GROUP)
    return (
        requests.select("request_id", *keys)
        .lazy()
        .join(views, on=keys, how="left", maintain_order="left")
        .join(cat, on=keys[1], how="left", suffix="_cat", maintain_order="left")
        .with_columns([pl.coalesce(k, k + "_cat").alias(k) for k in GROUP])
        .select("request_id", *keys, *GROUP)
        .collect(engine="streaming")
    )


def contacts(history, cutoff, requests, future=False):
    t = pl.col(TIME)
    window = ((t >= cutoff) & (t < cutoff + DAY)) if future else t < cutoff
    return (
        lazy(history)
        .filter(window & (pl.col("event_type") == "first_text_message"))
        .select("user_id", "item_id")
        .join(requests.select("user_id").unique().lazy(), on="user_id", how="semi")
        .unique()
    )


def invalid_items(pairs, q, catalog, history, cutoff):
    checked = (
        pairs.lazy()
        .join(q.lazy(), on="request_id", how="left")
        .join(lazy(catalog).select("item_id", *GROUP), on="item_id", how="left", suffix="_item")
        .join(
            contacts(history, cutoff, q).with_columns(prior=pl.lit(True)),
            on=["user_id", "item_id"],
            how="left",
        )
    )
    valid = (pl.col("item_id") != pl.col("anchor_item_id")) & pl.col("prior").is_null()
    for k in GROUP:
        valid &= pl.col(k) == pl.col(k + "_item")
    return checked.filter(~valid.fill_null(False)).collect(engine="streaming")


def validate_submission(df, requests, catalog, history, cutoff):
    validate_request_schema(requests)
    if df.columns != ["request_id", "item_ids"] or not df["request_id"].equals(
        requests["request_id"]
    ):
        raise ValueError("header, order or coverage")
    lists = []
    for s in df["item_ids"]:
        ids = (s or "").split()
        if (
            len(ids) > 10
            or len(set(ids)) != len(ids)
            or " ".join(ids) != (s or "")
            or any(str(int(i)) != i for i in ids)
        ):
            raise ValueError("invalid list")
        lists.append(list(map(int, ids)))
    pairs = (
        df.select("request_id")
        .with_columns(
            pl.Series("item_id", lists, dtype=pl.List(lazy(catalog).collect_schema()["item_id"]))
        )
        .explode("item_id")
        .drop_nulls()
    )
    q = metadata(requests, catalog, history, cutoff)
    bad = invalid_items(pairs, q, catalog, history, cutoff)
    if len(bad):
        raise ValueError(f"{len(bad)} ineligible items")
    return dict(rows=len(df), empty=sum(not x for x in lists), items=len(pairs))
