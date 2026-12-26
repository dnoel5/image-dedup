# image-dedup

Two complementary approaches to finding and cleaning up duplicate images safely (sending duplicates to the system Trash / Recycle Bin rather than permanently deleting them):

1. **`erase_dup.py` — Perceptual hashing (CPU, lightweight)**: Fast near-duplicate detection using `imagehash` with multiprocessing, persistent hash caching, and optional **protected directory** rules (keep reference copies intact even if newer).
2. **`dupgpu.py` — Semantic embeddings (GPU/CPU, CLIP + HNSW)**: Detects resized, recompressed, cropped, or visually equivalent images using `open_clip` (`ViT-B-32`), approximate nearest-neighbor search (`hnswlib`), a SQLite WAL embedding cache, and automatic keeper selection (highest resolution, then largest file size).

## Comparing the Two Approaches

| Feature | `erase_dup.py` | `dupgpu.py` |
|---|---|---|
| Method | Perceptual hash (`imagehash`, Hamming distance) | CLIP embeddings (`ViT-B-32`) + HNSW cosine similarity |
| Best for | Exact & lightly re-encoded duplicates | Near-duplicates, crops, resizes, heavier edits |
| Cache | Pickle checkpoint per batch | SQLite (WAL mode) keyed by path, mtime, and size |
| Search index | Hash table scan | HNSW approximate nearest-neighbor graph |
| Keeper rule | Protected dir wins; otherwise oldest (`ctime`) | Highest pixel area (`w × h`), then file size |
| Deletion safety | Dry-run by default; `--apply` uses `send2trash` | `--dry-run` flag; moves duplicates via `send2trash` |

## Quickstart

```bash
git clone https://github.com/dnoel5/image-dedup.git
cd image-dedup
python3 -m venv .venv
source .venv/bin/activate

# Lightweight perceptual-hash tool only:
pip install -r requirements-phash.txt

# Or full install including CLIP + PyTorch + HNSW:
pip install -r requirements.txt
```

### 1. Perceptual Hash (`erase_dup.py`)

```bash
# Preview duplicates inside ./incoming (safe dry-run by default)
python erase_dup.py --target-dir ./incoming

# Protect a reference archive: target copies matching anything in ./archive are flagged
python erase_dup.py --target-dir ./incoming --protected-dir ./archive

# Actually move duplicates to Trash
python erase_dup.py --target-dir ./incoming --protected-dir ./archive --threshold 5 --apply
```

### 2. Semantic GPU Dedup (`dupgpu.py`)

```bash
# Preview near-duplicates and write a CSV audit log
python dupgpu.py --root ./photos --threshold 0.985 --dry-run

# Move duplicates to Trash/Recycle Bin (auto-uses CUDA if available)
python dupgpu.py --root ./photos --threshold 0.985 --batch 64
```

Run either script with `--help` for all options (`--cache`, `--rebuild-cache`, `--log-dir`, `--batch-size`).

## Design Notes

- **Incremental caching**: Both scripts cache computed representations keyed by file path (and `mtime`/`size` in `dupgpu.py`), so repeat runs over large libraries only process new or modified images.
- **Safety first**: Neither tool calls `os.remove`. Duplicates go to the OS Trash/Recycle Bin via `send2trash`, and both support non-destructive dry runs with CSV/text audit logs.
- **Why HNSW after perceptual hashing**: Pairwise comparison across tens of thousands of embeddings scales as $O(n^2)$; `hnswlib` keeps nearest-neighbor lookup fast while avoiding false negatives from simple byte or hash checks.

## License

MIT — see [LICENSE](LICENSE).
