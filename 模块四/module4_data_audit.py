from pathlib import Path
import csv, hashlib
from collections import Counter
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / 'data_audit_module4.csv'

def sha256(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def audit(dataset, manifest, image_col, split_col, base, id_col):
    with manifest.open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    queries = [r for r in rows if r[split_col] == 'query']
    galleries = [r for r in rows if r[split_col] == 'gallery']
    images = [base / r[image_col] for r in rows]
    missing = sum(1 for p in images if not p.is_file())
    hashes = [sha256(p) for p in images if p.is_file()]
    duplicates = sum(v - 1 for v in Counter(hashes).values() if v > 1)
    eyes = {r['eye_id'] for r in rows}
    q_eyes = {r['eye_id'] for r in queries}
    g_eyes = {r['eye_id'] for r in galleries}
    no_gallery = sorted(q_eyes - g_eyes)
    data_clean = ROOT / 'data_clean'
    sizes = sorted({Image.open(p).size for p in images if p.is_file()})
    split_values = sorted({r[split_col] for r in rows})
    q_ids = {r[id_col] for r in queries}
    g_ids = {r[id_col] for r in galleries}
    return {
        'dataset': dataset,
        'manifest': manifest.relative_to(ROOT).as_posix(),
        'total_records': len(rows),
        'query_count': len(queries),
        'gallery_count': len(galleries),
        'unique_eyes': len(eyes),
        'missing_image_files': missing,
        'duplicate_image_hashes_extra': duplicates,
        'query_eyes_without_gallery': len(no_gallery),
        'query_gallery_id_overlap': len(q_ids & g_ids),
        'query_gallery_eye_overlap': len(q_eyes & g_eyes),
        'split_values': '|'.join(split_values),
        'unexpected_split_records': len(rows) - len(queries) - len(galleries),
        'data_clean_present': data_clean.is_dir(),
        'split_field': split_col,
        'image_sizes': '|'.join(f'{w}x{h}' for w, h in sizes),
        'manifest_sha256': sha256(manifest),
        'image_root': base.name,
        'note': (
            f"split field='{split_col}'; no legacy data_clean directory; "
            "query and gallery share eye_id labels by design but do not share image ids"
        ),
    }

rows = [
    audit('fire', ROOT / 'fire' / 'manifest_unique.csv', 'rel_split_path', 'clean_split', ROOT / 'fire', 'unique_id'),
    audit('vistel', ROOT / 'vistel' / 'manifest.csv', 'rel_img_path', 'split', ROOT / 'vistel', 'image_id'),
]
with OUT.open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row)
print('wrote', OUT)
