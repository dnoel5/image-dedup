#!/usr/bin/env python3
"""
Find and remove duplicate images using perceptual hashing.

Scans an optional protected parent tree alongside a target directory. Only
files inside --target-dir are eligible for deletion: if a target file matches
a file in --protected-dir, the target copy is removed and the protected file
is always kept, regardless of age. Duplicates purely inside --target-dir keep
the oldest file (by ctime) and send newer copies to the system Trash.
"""

import argparse
import os
import pickle
import imagehash
from PIL import Image
from send2trash import send2trash
from multiprocessing import Pool, cpu_count
from collections import defaultdict
import time
from datetime import datetime
import logging

# === CONFIGURATION (overridden by CLI flags) ===
HASH_DIFF_THRESHOLD = 5

# Anchor all script-output files to the script's own directory, not the
# process cwd — a relative path here previously resolved against whatever
# directory the script happened to be launched from (e.g. /var/log),
# causing PermissionError on FileHandler('script.log').
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HASH_CACHE_FILE = os.path.join(SCRIPT_DIR, "image_hashes.pkl")
LOG_FILE = os.path.join(SCRIPT_DIR, "duplicates_log.txt")
PROCESSED_FILE = os.path.join(SCRIPT_DIR, "processed_files.txt")
BAD_IMAGE_LOG = os.path.join(SCRIPT_DIR, "bad_images.txt")

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp")
BATCH_SIZE = 100

# === LOGGING SETUP ===
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(SCRIPT_DIR, 'script.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# === HELPER FUNCTIONS ===

def is_image(filename):
    """Check if file has a valid image extension."""
    return filename.lower().endswith(VALID_EXTENSIONS)

def get_file_ctime(path):
    """
    Get file ctime, return 0 if not found.
    NOTE: on Linux, ctime is inode metadata-change time, not true creation
    time — it changes on copy/chmod/rename. If your files were copied or
    migrated, os.path.getmtime() may better reflect "which is the original".
    """
    try:
        return os.path.getctime(path)
    except (FileNotFoundError, OSError):
        return 0

def is_duplicate(h1_str, h2_str):
    """Check if two hash strings represent similar images (duplicates)."""
    if h1_str is None or h2_str is None:
        return False
    try:
        h1 = imagehash.hex_to_hash(h1_str)
        h2 = imagehash.hex_to_hash(h2_str)
        return h1 - h2 <= HASH_DIFF_THRESHOLD
    except Exception as e:
        logger.warning(f"Error comparing hashes: {e}")
        return False

def hash_image(filepath):
    """
    Compute perceptual hash of an image.
    Returns (filepath, hash_string) or (filepath, None) if error.
    Hash is stored as string for safe pickling.
    """
    try:
        with Image.open(filepath) as img:
            img.verify()  # Validate image format
        with Image.open(filepath) as img:
            h = imagehash.average_hash(img)
            return filepath, str(h)  # Convert to string for serialization
    except FileNotFoundError:
        logger.warning(f"File not found during hashing: {filepath}")
        return filepath, None
    except Exception as e:
        logger.error(f"Error hashing {filepath}: {e}")
        with open(BAD_IMAGE_LOG, 'a', encoding='utf-8') as f:
            f.write(f"{filepath} - {type(e).__name__}: {e}\n")
        return filepath, None

def load_processed():
    """Load set of already-processed file paths."""
    if os.path.exists(PROCESSED_FILE):
        try:
            with open(PROCESSED_FILE, 'r', encoding='utf-8') as f:
                return set(line.strip() for line in f if line.strip())
        except Exception as e:
            logger.warning(f"Could not load processed files: {e}")
            return set()
    return set()

def save_processed(processed_set):
    """Save set of processed file paths."""
    try:
        with open(PROCESSED_FILE, 'w', encoding='utf-8') as f:
            for path in sorted(processed_set):
                f.write(path + "\n")
    except Exception as e:
        logger.error(f"Could not save processed files: {e}")

def log_deletion(filepath, reason=""):
    """Incrementally log a deletion."""
    try:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            timestamp = datetime.now().isoformat()
            f.write(f"{timestamp} | {filepath} | {reason}\n")
    except Exception as e:
        logger.error(f"Could not write to log file: {e}")

def get_all_images(base_dir):
    """Generator: yield all image paths in directory tree."""
    try:
        for root, _, files in os.walk(base_dir):
            for file in files:
                if is_image(file):
                    yield os.path.join(root, file)
    except Exception as e:
        logger.error(f"Error walking directory {base_dir}: {e}")

def get_protected_images(parent_dir, exclude_dir):
    """
    Generator: yield all image paths under parent_dir, excluding the
    exclude_dir subtree entirely (used to index protected files outside
    the target directory without descending into target_dir itself).
    """
    norm_exclude = os.path.normpath(exclude_dir)
    try:
        for root, dirs, files in os.walk(parent_dir):
            if os.path.normpath(root) == norm_exclude:
                dirs[:] = []  # don't descend into target directory
                continue
            for file in files:
                if is_image(file):
                    yield os.path.join(root, file)
    except Exception as e:
        logger.error(f"Error walking directory {parent_dir}: {e}")

def save_hashes(hash_dict):
    """Save hash cache to disk."""
    try:
        with open(HASH_CACHE_FILE, 'wb') as f:
            pickle.dump(hash_dict, f)
        logger.debug(f"Saved {len(hash_dict)} hashes to cache")
    except Exception as e:
        logger.error(f"Could not save hash cache: {e}")

def load_hashes():
    """Load hash cache from disk."""
    if not os.path.exists(HASH_CACHE_FILE):
        logger.info("No hash cache found, starting fresh")
        return defaultdict(list)

    try:
        with open(HASH_CACHE_FILE, 'rb') as f:
            data = pickle.load(f)
    except EOFError:
        logger.warning("Hash cache is empty, starting fresh")
        return defaultdict(list)
    except Exception as e:
        logger.warning(f"Could not load hash cache ({e}), starting fresh")
        return defaultdict(list)

    # Normalize into defaultdict(list) with STRING hash keys and
    # (filepath, protected) tuple values.
    #   - Older caches may have stored a raw ImageHash object as the key
    #     instead of its string form (breaks hex_to_hash() later).
    #   - Even older caches stored bare filepath strings as values — those are
    #     assumed not protected (eligible for deduplication).
    result = defaultdict(list)
    if isinstance(data, dict):
        for k, v in data.items():
            key = k if isinstance(k, str) else str(k)
            raw_values = v if isinstance(v, list) else [v]
            normalized = []
            for item in raw_values:
                if isinstance(item, tuple) and len(item) == 2:
                    normalized.append(item)
                else:
                    normalized.append((item, False))  # legacy: assume target, not protected
            result[key].extend(normalized)
    return result

def delete_file_safely(filepath, reason=""):
    """Safely delete a file to trash with error handling."""
    if not os.path.exists(filepath):
        logger.warning(f"File already gone: {filepath}")
        return False

    try:
        send2trash(filepath)
        logger.info(f"Deleted: {filepath}")
        log_deletion(filepath, reason)
        return True
    except Exception as e:
        logger.error(f"Failed to delete {filepath}: {e}")
        return False

def process_batch(filepaths, hash_dict, processed_set, protected=False, dry_run=True):
    """
    Process a batch of images: hash them and find/remove duplicates.

    protected=True means these files live outside the target directory and must
    NEVER be deleted — if a target file matches one, the target file is removed.
    protected=False means these are target files, eligible for deletion.

    Within-target duplicates keep the oldest file (by ctime) and remove newer ones.
    Returns count of files deleted (or that would be deleted in dry-run).
    """
    to_process = [fp for fp in filepaths if fp not in processed_set]

    if not to_process:
        logger.debug(f"All {len(filepaths)} files already processed")
        return 0

    logger.info(f"Hashing {len(to_process)} images...")

    with Pool(processes=cpu_count()) as pool:
        results = pool.map(hash_image, to_process)

    duplicates_found = 0

    for filepath, img_hash in results:
        if img_hash is None:
            processed_set.add(filepath)
            continue

        # Check against all existing hashes seen so far.
        matched_hash_key = None
        for existing_hash in list(hash_dict.keys()):
            if is_duplicate(img_hash, existing_hash):
                matched_hash_key = existing_hash
                break

        if matched_hash_key is None:
            hash_dict[img_hash] = [(filepath, protected)]
            processed_set.add(filepath)
            continue

        existing_entries = [(p, prot) for p, prot in hash_dict[matched_hash_key] if os.path.exists(p)]

        if not existing_entries:
            hash_dict[matched_hash_key] = [(filepath, protected)]
            processed_set.add(filepath)
            continue

        existing_protected_path = next((p for p, prot in existing_entries if prot), None)

        if protected:
            # This file itself can never be deleted.
            if existing_protected_path is not None:
                # Group already has a protected representative — nothing to do.
                pass
            else:
                # Existing entries are deletable target copies of a file that
                # also exists in the protected scope — the protected file wins.
                for p, _ in existing_entries:
                    if dry_run:
                        logger.info(f"[DRY RUN] Would delete (duplicate of protected file {filepath}): {p}")
                    else:
                        delete_file_safely(p, reason=f"duplicate of protected {filepath}")
                    processed_set.add(p)
                    duplicates_found += 1
                hash_dict[matched_hash_key] = [(filepath, True)]
            processed_set.add(filepath)
            continue

        # This file is a target (deletable) file.
        if existing_protected_path is not None:
            # A protected copy already exists — this target copy goes.
            if dry_run:
                logger.info(f"[DRY RUN] Would delete (duplicate of protected file {existing_protected_path}): {filepath}")
            else:
                delete_file_safely(filepath, reason=f"duplicate of protected {existing_protected_path}")
            processed_set.add(filepath)
            duplicates_found += 1
            continue

        # Both current and existing are target files — keep oldest, delete newer.
        current_ctime = get_file_ctime(filepath)
        oldest_existing_path = min((p for p, _ in existing_entries), key=get_file_ctime)
        oldest_ctime = get_file_ctime(oldest_existing_path)

        if current_ctime < oldest_ctime:
            for p, _ in existing_entries:
                if dry_run:
                    logger.info(f"[DRY RUN] Would delete (newer duplicate): {p}")
                else:
                    delete_file_safely(p, reason=f"duplicate of {filepath} (kept oldest)")
                processed_set.add(p)
                duplicates_found += 1
            hash_dict[matched_hash_key] = [(filepath, False)]
        else:
            if dry_run:
                logger.info(f"[DRY RUN] Would delete (newer duplicate): {filepath}")
            else:
                delete_file_safely(filepath, reason=f"duplicate of {oldest_existing_path} (kept oldest)")
            hash_dict[matched_hash_key] = [(oldest_existing_path, False)]
            duplicates_found += 1

        processed_set.add(filepath)

    return duplicates_found

def main():
    global HASH_DIFF_THRESHOLD
    parser = argparse.ArgumentParser(
        description="Find and remove duplicate images using perceptual hashing (sends duplicates to Trash)."
    )
    parser.add_argument(
        "--target-dir",
        required=True,
        help="Directory whose duplicate images are eligible to be sent to Trash.",
    )
    parser.add_argument(
        "--protected-dir",
        default=None,
        help="Optional parent/reference directory whose images are never deleted (target copies matching these are removed).",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=HASH_DIFF_THRESHOLD,
        help="Maximum perceptual hash Hamming distance to treat two images as duplicates (default: 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Images processed per checkpoint batch (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually move duplicates to Trash. Without this flag, runs in dry-run preview mode.",
    )
    args = parser.parse_args()

    target_dir = os.path.abspath(args.target_dir)
    protected_dir = os.path.abspath(args.protected_dir) if args.protected_dir else None
    dry_run = not args.apply
    HASH_DIFF_THRESHOLD = args.threshold

    logger.info(
        f"Starting duplicate image scan: target={target_dir}, protected_scope={protected_dir} (dry_run={dry_run})"
    )

    hash_dict = load_hashes()
    processed_set = load_processed()

    protected_images = list(get_protected_images(protected_dir, target_dir)) if protected_dir else []
    target_images = list(get_all_images(target_dir))
    logger.info(f"Found {len(protected_images)} protected images, {len(target_images)} target images")

    total_duplicates = 0
    start_time = time.time()

    # Pass 1: index protected images (never deleted).
    if protected_images:
        logger.info("Indexing protected images...")
        for i in range(0, len(protected_images), args.batch_size):
            batch = protected_images[i:i + args.batch_size]
            dup_count = process_batch(batch, hash_dict, processed_set, protected=True, dry_run=dry_run)
            total_duplicates += dup_count
            save_hashes(hash_dict)
            save_processed(processed_set)
            done = min(i + args.batch_size, len(protected_images))
            logger.info(f"Protected indexing progress: {done}/{len(protected_images)}")

    # Pass 2: process target images — eligible for deletion.
    logger.info("Processing target images for duplicates...")
    for i in range(0, len(target_images), args.batch_size):
        batch = target_images[i:i + args.batch_size]
        dup_count = process_batch(batch, hash_dict, processed_set, protected=False, dry_run=dry_run)
        total_duplicates += dup_count
        save_hashes(hash_dict)
        save_processed(processed_set)
        done = min(i + args.batch_size, len(target_images))
        logger.info(f"Target progress: {done}/{len(target_images)} processed, {total_duplicates} duplicates found so far")

    elapsed = time.time() - start_time
    logger.info(f"Done in {elapsed:.1f}s. Total duplicates found/removed: {total_duplicates} (dry_run={dry_run})")

if __name__ == "__main__":
    main()
