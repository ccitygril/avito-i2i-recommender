import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from .config import GROUP, PAIR, THREADS, T, catalog, history


def compile_engine():
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("Нужен g++ или clang++ с поддержкой C++17")
    temp = Path(tempfile.mkdtemp(prefix="neighbors_"))
    source = Path(__file__).with_name("neighbors.cpp")

    target = temp / "graph.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "-pthread",
            str(source),
            "-o",
            str(target),
        ],
        check=True,
    )
    return target


CORE = """priority pool_rank personal_pos als_rank als_score pop_rank
age views favorites fav_age span recent session_visits returns days gap
watch peak gaps mean_gap long_views pauses after_fav view_share coverage since_chat
user_views user_fav user_msg session_views gv gf gm gv6 gm6
towns last_chat anchor_age n_seen group_size save_chat slow_chat relative_gv
lv lf lm lv6 loc_age matching loc_share loc_chat_share loc_recent
oldest last msg_age fav_latest v f m v7 f7 m7 v1 f1 m1 v6 f6 m6 vh v15 heat
buyers1 avg_dwell msg_rate fav_rate msg_rate1 acceleration since_anchor msg_rate7 recent_frac""".split()
GCOLS = """degree rank votes mass peak favorites chats freshness score common anchor source_chat
coverage dominance chat_fraction fav_fraction fresh_fraction contact_fraction hot_score per_view""".split()
COLS = CORE + [f"d{d}_{c}" for d in [3, 10, 21] for c in GCOLS] + ["peer_peak", "peer_total"]
assert len(CORE) == 80 and len(COLS) == len(set(COLS)) == 142

EXTRA = """seq_rank seq_score seq_next seq_prev seq_fast seq_direct seq_chat seq_fav seq_anchor seq_intent seq_support
seq_peak seq_today seq_nearby seq_cluster seq_hits seq_gap seq_forward seq_follows seq_dir seq_frac seq_strength seq_cr
rare_rank rare_score local_rank local_score affinity supply local_density local_market local_graph
recent_heat personal_heat heat_ratio popularity_gap new_to_anchor new_to_town new_to_group velocity heat_per_view
close_contact entered first_group last_saved watch_pct watch_rel after_saved after_anchor in_half_hour in_day
retained recent_gap pending session_frac has_gap at_end last_action session_id next_gap adj_anchor
focus last_focus chat_after resume chat_before mean_focus focus_share top3""".split()
COLS = COLS + EXTRA
assert len(set(COLS)) == len(COLS)


def start_engine(libpath):
    lib = ctypes.CDLL(str(libpath))
    ptr = ctypes.c_void_p
    num = ctypes.c_int
    lib.setup.argtypes = [num, ptr, num, ptr, ptr, ptr, num, num]
    lib.index_at.argtypes = [num]
    lib.batch.argtypes = [num, ptr, ptr, ptr, ptr, ptr, ptr, ptr, num, num]
    lib.batch.restype = None
    lib.release_all.restype = None
    lib.release_all.argtypes = []
    meta = (
        catalog.drop_nulls(GROUP)
        .select("item_id", *GROUP, "location_id")
        .collect(engine="streaming")
        .sort("item_id")
    )
    cat = np.ascontiguousarray(meta.to_numpy(), dtype=np.int32)
    del meta
    # В данных события имеют точность до секунды. Два младших бита хранят тип.
    typ = (
        pl.when(pl.col("event_type") == "view")
        .then(0)
        .when(pl.col("event_type") == "favorite")
        .then(1)
        .otherwise(2)
    )
    raw = history.select(*PAIR, ((T // 1_000_000) * 4 + typ).cast(pl.Int32).alias("stamp")).collect(
        engine="streaming"
    )
    u, i, s = (
        np.ascontiguousarray(raw[key].to_numpy(), dtype=np.int32)
        for key in ["user_id", "item_id", "stamp"]
    )
    ubits = (int(raw["user_id"].n_unique() * 1.4) + 1).bit_length()
    bits = (int((len(cat) + raw["item_id"].n_unique()) * 1.1) + 1).bit_length()
    ni = lib.setup(
        len(cat), cat.ctypes.data, len(u), u.ctypes.data, i.ctypes.data, s.ctypes.data, bits, ubits
    )
    print(f"Загружено {len(u):,} событий, {ni:,} ID объявлений", flush=True)
    return lib


def engine_batch(lib, q, als):
    req = np.ascontiguousarray(
        q.select(
            "user_id",
            "anchor_item_id",
            *GROUP,
            "anchor_location",
            pl.col("anchor_view_offset_us") // 1_000_000,
        ).to_numpy(),
        dtype=np.int32,
    )
    n = len(q)
    aids = np.zeros((n, 100), np.int32)
    vals = np.zeros_like(aids, dtype=np.float32)
    start = int(q["qid"][0])
    rows = als.filter(pl.col("qid").is_between(start, start + n - 1))
    a = rows["qid"].to_numpy().astype(int) - start
    b = rows["als_rank"].to_numpy() - 1
    aids[a, b] = rows["item_id"].to_numpy()
    vals[a, b] = rows["als"].to_numpy()
    counts = np.bincount(a, minlength=n).astype(np.int32)
    sizes = np.zeros(n, np.int32)
    ids = np.zeros((n, 420), np.int32)
    X = np.zeros((n, 420, len(COLS)), np.float32)
    lib.batch(
        n, *[v.ctypes.data for v in (req, aids, vals, counts, sizes, ids, X)], len(COLS), THREADS
    )
    assert np.all((sizes >= 0) & (sizes <= 420)), sizes
    ok = np.arange(420)[None, :] < sizes[:, None]
    return np.repeat(q["qid"].to_numpy(), sizes), ids[ok], X[ok]
