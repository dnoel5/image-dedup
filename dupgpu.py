import os
import sys
import argparse
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict, Optional
from PIL import Image, UnidentifiedImageError

import torch
import torchvision.transforms as T
import open_clip
import hnswlib
from send2trash import send2trash
from tqdm import tqdm

# ---------- Defaults ----------
DEFAULT_ROOT = "."
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
BATCH_SIZE = 64
SIM_THRESHOLD = 0.985         # cosine similarity threshold for near-duplicates
M = 32                         # HNSW graph degree
EF_CONSTRUCT = 200
EF_SEARCH = 100
DEFAULT_LOG_DIR = "logs"
DEFAULT_CACHE = "clip_cache.sqlite"
# ------------------------------

def list_images(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]

def load_model(device: torch.device):
    model, _, _ = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device
    )
    transform = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711))
    ])
    model.eval()
    return model, transform

def file_sig(p: Path) -> Tuple[float, int]:
    st = p.stat()
    return (st.st_mtime, st.st_size)

# ---------- SQLite cache ----------
def cache_open(cache_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(cache_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS files (
            path TEXT PRIMARY KEY,
            mtime REAL NOT NULL,
            size INTEGER NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            emb BLOB NOT NULL
        )
    """)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn

def cache_get(conn: sqlite3.Connection, path: str, mtime: float, size: int) -> Optional[Tuple[np.ndarray,int,int]]:
    cur = conn.execute("SELECT emb, width, height FROM files WHERE path=? AND mtime=? AND size=?", (path, mtime, size))
    row = cur.fetchone()
    if row is None:
        return None
    emb_blob, w, h = row
    emb = np.frombuffer(emb_blob, dtype=np.float32)
    return emb, w, h

def cache_put(conn: sqlite3.Connection, path: str, mtime: float, size: int, width: int, height: int, emb: np.ndarray):
    conn.execute(
        "REPLACE INTO files(path, mtime, size, width, height, emb) VALUES (?,?,?,?,?,?)",
        (path, mtime, size, width, height, emb.astype(np.float32).tobytes())
    )

# ---------- Embeddings (with cache) ----------
def image_to_tensor(path: Path, transform):
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        return transform(im), w, h

@torch.inference_mode()
def embed_paths_cached(paths: List[Path],
                       model,
                       transform,
                       device: torch.device,
                       batch_size: int,
                       conn: sqlite3.Connection) -> Tuple[np.ndarray, List[int], Dict[int, Tuple[int,int]] , int, int]:
    """
    Returns:
      embs_np: (N, D) normalized embeddings
      ok_idx: list of original indices for which we have embeddings
      wh_lookup: map from original index -> (width,height)
      n_cached, n_computed: counts
    """
    embs_list = []
    ok_idx = []
    wh_lookup: Dict[int, Tuple[int,int]] = {}
    buf_imgs = []
    buf_meta = []  # (orig_idx, path_str, mtime, size, width, height)

    n_cached = 0
    n_computed = 0

    for i, p in enumerate(tqdm(paths, desc="Preparing (cache)")):
        path_str = str(p)
        try:
            mtime, size = file_sig(p)
        except FileNotFoundError:
            continue

        # Try cache
        got = cache_get(conn, path_str, mtime, size)
        if got is not None:
            emb_np, w, h = got
            embs_list.append(emb_np)
            ok_idx.append(i)
            wh_lookup[i] = (w, h)
            n_cached += 1
            continue

        # Need to compute
        try:
            tensor, w, h = image_to_tensor(p, transform)
        except (UnidentifiedImageError, OSError):
            continue

        buf_imgs.append(tensor)
        buf_meta.append((i, path_str, mtime, size, w, h))

        if len(buf_imgs) == batch_size:
            t = torch.stack(buf_imgs, 0).to(device, non_blocking=True)
            e = model.encode_image(t)
            e = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
            for row, (orig_i, path_s, mt, sz, w, h) in zip(e, buf_meta):
                cache_put(conn, path_s, mt, sz, w, h, row)
                embs_list.append(row)
                ok_idx.append(orig_i)
                wh_lookup[orig_i] = (w, h)
                n_computed += 1
            conn.commit()
            buf_imgs, buf_meta = [], []

    # flush any remaining
    if buf_imgs:
        t = torch.stack(buf_imgs, 0).to(device, non_blocking=True)
        e = model.encode_image(t)
        e = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
        for row, (orig_i, path_s, mt, sz, w, h) in zip(e, buf_meta):
            cache_put(conn, path_s, mt, sz, w, h, row)
            embs_list.append(row)
            ok_idx.append(orig_i)
            wh_lookup[orig_i] = (w, h)
            n_computed += 1
        conn.commit()

    if not embs_list:
        return np.empty((0,0), dtype=np.float32), [], {}, n_cached, n_computed

    embs_np = np.vstack(embs_list).astype(np.float32)
    return embs_np, ok_idx, wh_lookup, n_cached, n_computed

# ---------- HNSW + grouping ----------
def build_hnsw(embs: np.ndarray, m=M, ef_con=EF_CONSTRUCT) -> hnswlib.Index:
    dim = embs.shape[1]
    index = hnswlib.Index(space='cosine', dim=dim)
    index.init_index(max_elements=embs.shape[0], ef_construction=ef_con, M=m)
    index.add_items(embs, list(range(embs.shape[0])))
    index.set_ef(EF_SEARCH)
    return index

def groups_from_hnsw(index: hnswlib.Index, embs: np.ndarray, threshold: float) -> List[List[int]]:
    n = embs.shape[0]
    if n < 2:
        return []
    k = 10
    labels, dists = index.knn_query(embs, k=k)
    # distance = 1 - cosine_similarity  => sim = 1 - dist
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j, dist in zip(labels[i], dists[i]):
            if j == -1 or j == i:
                continue
            sim = 1.0 - float(dist)
            if sim >= threshold:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False]*n
    comps = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        comp = []
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        if len(comp) > 1:
            comps.append(comp)
    return comps

def choose_keeper(paths: List[Path], idxs: List[int], wh_lookup: Dict[int, Tuple[int,int]]) -> int:
    scores = []
    for i in idxs:
        p = paths[i]
        w, h = wh_lookup.get(i, (0,0))
        try:
            if w == 0 or h == 0:
                with Image.open(p) as im:
                    w, h = im.size
        except Exception:
            w = h = 0
        try:
            sz = p.stat().st_size
        except FileNotFoundError:
            sz = 0
        scores.append((w*h, sz))
    best_local = max(range(len(idxs)), key=lambda k: (scores[k][0], scores[k][1]))
    return idxs[best_local]

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="CLIP + HNSW semantic image deduplicator with SQLite cache and Trash/Recycle Bin support")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="Root directory to scan recursively.")
    ap.add_argument("--batch", type=int, default=BATCH_SIZE, help="Embedding batch size.")
    ap.add_argument("--threshold", type=float, default=SIM_THRESHOLD, help="Cosine similarity threshold [0..1].")
    ap.add_argument("--dry-run", action="store_true", help="Report only; do not move files.")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR, help="Directory to store timestamped logs.")
    ap.add_argument("--cache", default=DEFAULT_CACHE, help="SQLite cache file path.")
    ap.add_argument("--rebuild-cache", action="store_true", help="Drop and rebuild the cache.")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"❌ Root not found: {root}")
        sys.exit(1)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = log_dir / f"dedupe_{ts}.csv"

    cache_path = Path(args.cache)
    if args.rebuild_cache and cache_path.exists():
        cache_path.unlink(missing_ok=True)

    conn = cache_open(cache_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"✅ Using GPU for embeddings: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ CUDA not detected; embeddings on CPU will be slower.")

    files = list_images(root)
    if not files:
        print("No images found.")
        return

    model, transform = load_model(device)

    embs, ok_idx, wh_lookup, n_cached, n_computed = embed_paths_cached(
        files, model, transform, device, args.batch, conn
    )
    print(f"🧠 Cache hits: {n_cached} | Newly embedded: {n_computed}")

    if embs.size == 0 or len(ok_idx) < 2:
        print("Not enough embeddable images to compare.")
        return

    index = build_hnsw(embs)
    groups = groups_from_hnsw(index, embs, args.threshold)
    print(f"🔎 Found {len(groups)} near-duplicate groups at threshold {args.threshold}")

    # map compact embeddings row -> original file index
    idx_map = [ok for ok in ok_idx]

    ops = []
    recycled = 0
    for g in groups:
        orig = [idx_map[i] for i in g]
        keeper_idx = choose_keeper(files, orig, wh_lookup)
        keeper_path = files[keeper_idx]
        for o in orig:
            p = files[o]
            if p == keeper_path:
                ops.append(("KEEP", str(p), str(keeper_path)))
            else:
                if args.dry_run:
                    ops.append(("WOULD_RECYCLE", str(p), str(keeper_path)))
                else:
                    try:
                        send2trash(str(p))
                        recycled += 1
                        ops.append(("RECYCLE", str(p), str(keeper_path)))
                    except Exception as e:
                        ops.append((f"ERROR: {e}", str(p), str(keeper_path)))

    df = pd.DataFrame(ops, columns=["action", "path", "group_keeper"])
    df.to_csv(log_path, index=False, encoding="utf-8")

    if args.dry_run:
        print(f"📝 Dry run complete. Log: {log_path}")
    else:
        print(f"🗑️ Recycled {recycled} files. Log: {log_path}")

if __name__ == "__main__":
    main()
