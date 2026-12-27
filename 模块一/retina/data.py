"""读取组内统一的 data_clean：Vistel（40 查询 / 158 图库）和 FIRE clean_split（41 / 81）。"""
import csv
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "数据集"


@dataclass
class Dataset:
    name: str
    queries: list = field(default_factory=list)      # 待认证的照片
    gallery: list = field(default_factory=list)      # 图库照片
    eye: dict = field(default_factory=dict)          # 照片 -> 是哪只眼睛
    category: dict = field(default_factory=dict)     # FIRE 的 S/P/A 类别


def load(name, data_dir=DATA_DIR):
    root = Path(data_dir) / name.lower()
    if (root / name.lower()).is_dir():               # 兼容解压后多一层同名文件夹
        root = root / name.lower()
    # 两个数据集的清单文件名和列名不同
    table, path_col, split_col = {
        "Vistel": ("manifest.csv", "rel_img_path", "split"),
        "FIRE": ("manifest_unique.csv", "rel_split_path", "clean_split"),
    }[name]
    ds = Dataset(name)
    # 按清单把每张照片分到查询或图库，并记下它是哪只眼
    with (root / table).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = root / row[path_col]
            (ds.queries if row[split_col] == "query" else ds.gallery).append(p)
            ds.eye[p] = row["eye_id"]
            ds.category[p] = row.get("categories_involved", "")
    ds.queries.sort(key=lambda p: p.name)
    ds.gallery.sort(key=lambda p: p.name)
    return ds
