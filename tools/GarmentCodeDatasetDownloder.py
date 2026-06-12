"""
GarmentCodeData 精简批量下载器
==============================
从 ETH libdrive 流式下载 tar.gz，只提取 specification.json（+ 可选 segmentation.txt）。

用法:
  # 下载 batch 0~35（全部）
  python tools/GarmentCodeDatasetDownloder.py --batches 0-35

  # 只下载 batch 0
  python tools/GarmentCodeDatasetDownloder.py --batches 0

  # 下载 batch 0~2，每个 batch 最多 500 个 spec
  python tools/GarmentCodeDatasetDownloder.py --batches 0-2 --max_specs 500

  # 预览已完成的 batch 状态
  python tools/GarmentCodeDatasetDownloder.py --status
"""

import argparse
import tarfile
import time
from pathlib import Path

import requests
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ============================================================
# 配置
# ============================================================

SHARE_TOKEN = "4UtC8smtLOGwKoZ"
REMOTE_BASE = "/GarmentCodeData_v2"
OUT_BASE = Path("./datas")
BATCH_PREFIX = "garments_5000_"          # batch 命名前缀
TOTAL_BATCHES = 36                        # 0 ~ 35

# ============================================================
# 工具函数
# ============================================================


def make_session():
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=3,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=None,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=2, pool_maxsize=2)
    session.mount("https://", adapter)
    session.headers.update({
        "User-Agent": "GarmentCodeData-minimal-downloader/0.3",
        "Connection": "close",
    })
    return session


def should_keep(name: str, save_segmentation: bool = False) -> bool:
    lower = name.lower()
    if lower.endswith("specification.json"):
        return True
    if save_segmentation and lower.endswith("sim_segmentation.txt"):
        return True
    return False


def safe_output_path(member_name: str, out_dir: Path) -> Path:
    """防止 tar path traversal"""
    parts = []
    for p in Path(member_name).parts:
        if p in ("", ".", ".."):
            continue
        parts.append(p)
    return out_dir.joinpath(*parts)


def count_existing_specs(batch_name: str) -> int:
    """统计某个 batch 已经下载了多少个 specification.json"""
    batch_dir = OUT_BASE
    pattern = f"{batch_dir}/**/*_specification.json"
    # 简单计数：遍历 batch 对应的文件
    count = 0
    for p in batch_dir.rglob("*_specification.json"):
        count += 1
    return count


def probe_batches(batch_range: range) -> list[int]:
    """探测哪些 batch 实际存在，返回存在的 batch 序号列表"""
    session = make_session()
    existing = []
    url = f"https://libdrive.ethz.ch/index.php/s/{SHARE_TOKEN}/download"

    print("Probing available batches...")
    for i in batch_range:
        batch = f"{BATCH_PREFIX}{i}"
        params = {
            "path": f"{REMOTE_BASE}/{batch}/default_body",
            "files": "data.tar.gz",
        }
        try:
            r = session.head(url, params=params, timeout=15)
            if r.status_code == 200:
                size_gb = float(r.headers.get("Content-Length", 0)) / (1024 ** 3)
                print(f"  [{r.status_code}] {batch}  ~{size_gb:.1f} GB")
                existing.append(i)
            else:
                print(f"  [{r.status_code}] {batch}  (skipping)")
        except Exception as e:
            print(f"  [ERR] {batch}: {e}")
    print(f"  {len(existing)} batch(es) available\n")
    return existing


def download_batch(
    batch_idx: int,
    session: requests.Session,
    max_specs: int | None = None,
    save_segmentation: bool = False,
) -> tuple[int, int]:
    """
    下载并解压单个 batch 的 tar.gz。
    返回: (保存文件数, spec json 数)
    """
    batch_name = f"{BATCH_PREFIX}{batch_idx}"
    remote_dir = f"{REMOTE_BASE}/{batch_name}/default_body"
    out_dir = OUT_BASE

    url = f"https://libdrive.ethz.ch/index.php/s/{SHARE_TOKEN}/download"
    params = {"path": remote_dir, "files": "data.tar.gz"}

    with session.get(url, params=params, stream=True, timeout=(10, 600)) as r:
        r.raise_for_status()

        content_type = r.headers.get("Content-Type", "")
        total = int(r.headers.get("Content-Length", "0") or 0)

        if "text/html" in content_type.lower():
            preview = r.raw.read(300)
            print(f"  [{batch_name}] HTML returned (likely 404/redirect). Preview: {preview[:200]}")
            return 0, 0

        desc = f"{batch_name}"
        progress = tqdm(
            total=total if total else None,
            unit="B", unit_scale=True, desc=desc,
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )

        class ProgressReader:
            def __init__(self, raw):
                self.raw = raw
            def read(self, n=-1):
                chunk = self.raw.read(n)
                if chunk:
                    progress.update(len(chunk))
                return chunk

        kept = 0
        specs = 0

        try:
            with tarfile.open(fileobj=ProgressReader(r.raw), mode="r|gz") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    if not should_keep(member.name, save_segmentation):
                        continue

                    out_path = safe_output_path(member.name, out_dir)
                    out_path.parent.mkdir(parents=True, exist_ok=True)

                    f = tar.extractfile(member)
                    if f is None:
                        continue

                    with open(out_path, "wb") as out:
                        while True:
                            chunk = f.read(1024 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)

                    kept += 1
                    if member.name.lower().endswith("specification.json"):
                        specs += 1

                    if max_specs is not None and specs >= max_specs:
                        break

        finally:
            progress.close()

    return kept, specs


def show_status():
    """显示当前已下载数据统计"""
    spec_files = sorted(OUT_BASE.rglob("*_specification.json"))
    total_specs = len(spec_files)

    # 按 batch 分组统计
    batch_counts = {}
    for sf in spec_files:
        # 文件名格式: rand_XXXXXXXXXX/rand_XXXXXXXXXX_specification.json
        # 或直接在子目录中
        parent = sf.parent.name if sf.parent != OUT_BASE else "root"
        batch_counts[parent] = batch_counts.get(parent, 0) + 1

    # 统计总目录数（每件衣服一个目录）
    clothing_dirs = set()
    for sf in spec_files:
        clothing_dirs.add(sf.parent)

    print(f"Download status:")
    print(f"  Total specification.json: {total_specs}")
    print(f"  Total garments (unique dirs): {len(clothing_dirs)}")
    print(f"  Output directory: {OUT_BASE.resolve()}")

    if total_specs > 0:
        # 每个 batch 有多少
        if len(batch_counts) > 1:
            print(f"\n  Per-batch breakdown:")
            for k, v in sorted(batch_counts.items()):
                print(f"    {k}: {v} specs")


def main():
    parser = argparse.ArgumentParser(
        description="GarmentCodeData 精简批量下载器"
    )
    parser.add_argument(
        "--batches", type=str, default="0",
        help="下载哪些 batch。格式: '0' (单个), '0-5' (范围), '0,2,5' (列表), 'all' (全部 0-35)"
    )
    parser.add_argument(
        "--max_specs", type=int, default=None,
        help="每个 batch 最多下载多少个 specification.json (None=不限)"
    )
    parser.add_argument(
        "--save_segmentation", action="store_true",
        help="同时保存 sim_segmentation.txt（默认不保存）"
    )
    parser.add_argument(
        "--status", action="store_true",
        help="显示已下载数据统计，不下载新数据"
    )
    parser.add_argument(
        "--skip_probe", action="store_true",
        help="跳过探测，直接下载（用于已知存在的 batch）"
    )
    args = parser.parse_args()

    if args.status:
        show_status()
        return

    # 解析 --batches
    if args.batches.lower() == "all":
        batch_range = range(0, TOTAL_BATCHES)
    elif "-" in args.batches:
        parts = args.batches.split("-")
        batch_range = range(int(parts[0]), int(parts[1]) + 1)
    elif "," in args.batches:
        batch_range = [int(x.strip()) for x in args.batches.split(",")]
    else:
        batch_range = range(int(args.batches), int(args.batches) + 1)

    # 探测
    if args.skip_probe:
        existing = list(batch_range) if isinstance(batch_range, range) else batch_range
        print(f"Skipping probe, targeting {len(existing)} batch(es)")
    else:
        existing = probe_batches(batch_range if isinstance(batch_range, range) else range(min(batch_range), max(batch_range)+1))

    if not existing:
        print("No batches to download.")
        return

    # 下载
    print(f"Starting download of {len(existing)} batch(es)...")
    print(f"  Save segmentation: {args.save_segmentation}")
    if args.max_specs:
        print(f"  Max specs per batch: {args.max_specs}")
    print()

    session = make_session()
    total_kept = 0
    total_specs = 0

    for idx in existing:
        t0 = time.time()
        kept, specs = download_batch(
            batch_idx=idx,
            session=session,
            max_specs=args.max_specs,
            save_segmentation=args.save_segmentation,
        )
        elapsed = time.time() - t0
        total_kept += kept
        total_specs += specs
        print(f"  → {specs} specs ({kept} files) in {elapsed/60:.1f} min")

    print(f"\nAll done. Total: {total_specs} specs across {len(existing)} batch(es)")
    show_status()


if __name__ == "__main__":
    main()
