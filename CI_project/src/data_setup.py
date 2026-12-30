"""Prepare Fashion-MNIST using verified local IDX data or KaggleHub as a fallback.

The raw-byte SHA-256 values are frozen from the verified reference run. Unlike
a checksum of a gzip container, they survive lossless compression changes and
also detect any change to sample ordering, labels, pixels or IDX headers.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import os
import shutil
import tempfile
import zlib

from .paths import DATA as DATA_DIR
KAGGLE_DATASET = 'zalando-research/fashionmnist/versions/4'
REFERENCE = {
    'train-images-idx3-ubyte': (47040016, 'c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888'),
    'train-labels-idx1-ubyte': (60008, 'bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9'),
    't10k-images-idx3-ubyte': (7840016, '5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b'),
    't10k-labels-idx1-ubyte': (10008, '0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34'),
}

def check_idx(path, name):
    """Stream uncompressed bytes and compare exact length and SHA-256."""
    path = Path(path)
    expected_size, expected_hash = REFERENCE[name]
    h, size = hashlib.sha256(), 0
    try:
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                size += len(chunk)
                if size > expected_size:
                    return False
                h.update(chunk)
    except (OSError, EOFError, ValueError, zlib.error):
        return False
    return size == expected_size and h.hexdigest() == expected_hash

def invalid_files(data_dir=DATA_DIR):
    return [name for name in REFERENCE
            if not check_idx(Path(data_dir) / (name + '.gz'), name)]

def verify_local(data_dir=DATA_DIR):
    bad = invalid_files(data_dir)
    if bad:
        raise ValueError('Missing or invalid Fashion-MNIST IDX files: ' + ', '.join(bad)
                         + '. Run python -m src.data_setup to recover via KaggleHub.')
    print('PASS: all four Fashion-MNIST raw IDX SHA-256 fingerprints verified.')
    return True

def download_from_kaggle():
    # Deliberately lazy: a complete verified local dataset does not import or
    # call KaggleHub, contact Kaggle, or need API credentials.
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError('KaggleHub is required only for recovery. Install '
                           'requirements.txt or run pip install kagglehub.') from exc
    # KaggleHub can reuse its own versioned cache; do not force a fresh download.
    try:
        return Path(kagglehub.dataset_download(KAGGLE_DATASET))
    except Exception as exc:
        raise RuntimeError('KaggleHub could not retrieve Fashion-MNIST. Check '
                           'internet access/Kaggle authentication and retry. '
                           'No model or result has been modified.') from exc

def locate_verified(search_root, name):
    """Accept Kaggle raw IDX or gzip only when exact reference bytes match."""
    candidates = [search_root / name, search_root / (name + '.gz')]
    for filename in (name, name + '.gz'):
        candidates.extend(search_root.rglob(filename))
    for path in dict.fromkeys(candidates):
        if path.is_file() and check_idx(path, name):
            return path
    raise ValueError(f'KaggleHub data does not contain a verified {name}. '
                     'Refusing a changed, reordered, or CSV-only dataset.')

def ensure_data(data_dir=DATA_DIR):
    """Offline if valid; recover missing/corrupt members transactionally."""
    data_dir = Path(data_dir)
    bad = invalid_files(data_dir)
    if not bad:
        print('Dataset source: verified local cache; KaggleHub skipped (no download).')
        print('PASS: all four Fashion-MNIST raw IDX SHA-256 fingerprints verified.')
        return 'local'
    print('Missing/corrupt canonical gzip files:', ', '.join(bad))
    # An existing verified raw IDX is also local data; do not download it.
    local_raw = {name: data_dir / name for name in bad
                 if check_idx(data_dir / name, name)}
    needs_remote = [name for name in bad if name not in local_raw]
    cache = None
    if needs_remote:
        print('Requesting pinned KaggleHub dataset:', KAGGLE_DATASET)
        cache = download_from_kaggle()
    data_dir.mkdir(parents=True, exist_ok=True)
    # Stage every replacement and validate the entire resulting dataset before
    # installing any recovered file. Existing valid members are not rewritten.
    with tempfile.TemporaryDirectory(prefix='.fashion-mnist-', dir=data_dir) as tmp:
        staging = Path(tmp)
        for name in bad:
            source = local_raw[name] if name in local_raw else locate_verified(cache, name)
            target = staging / (name + '.gz')
            if source.suffix == '.gz':
                shutil.copyfile(source, target)
            else:
                with source.open('rb') as src, target.open('wb') as raw:
                    with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=6) as zipped:
                        shutil.copyfileobj(src, zipped)
            if not check_idx(target, name):
                raise ValueError(f'Staged file failed raw SHA-256 verification: {name}')
        for name in bad:
            os.replace(staging / (name + '.gz'), data_dir / (name + '.gz'))
    verify_local(data_dir)
    if needs_remote:
        print('Dataset source: KaggleHub recovery; verified and restored:', len(bad))
        return 'kagglehub'
    print('Dataset source: verified local raw IDX; KaggleHub skipped (no download).')
    return 'local'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true',
                        help='Verify local data only; never access the network.')
    args = parser.parse_args()
    if args.verify_only:
        verify_local()
    else:
        ensure_data()

if __name__ == '__main__':
    main()
