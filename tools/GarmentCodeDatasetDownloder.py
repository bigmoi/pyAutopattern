import tarfile
from pathlib import Path

import requests
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


SHARE_TOKEN = "4UtC8smtLOGwKoZ"

# 先测试 garments_5000_0
BATCH_NAME = "garments_5000_0"

# 只用 default_body
REMOTE_DIR = f"/GarmentCodeData_v2/{BATCH_NAME}/default_body"
REMOTE_FILE = "data.tar.gz"

OUT_DIR = Path(f"./GarmentCodeData_minimal/{BATCH_NAME}/default_body")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# smoke test: 先只抽 100 个 specification.json
# 跑通后可以改成 None，抽完整个 batch
MAX_SPECS = None

# True 时额外保存 sim_segmentation.txt
SAVE_SEGMENTATION = False


def make_session():
    session = requests.Session()

    retry = Retry(
        total=8,
        connect=8,
        read=8,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=None,
    )

    adapter = HTTPAdapter(max_retries=retry, pool_connections=2, pool_maxsize=2)
    session.mount("https://", adapter)

    session.headers.update({
        "User-Agent": "GarmentCodeData-minimal-downloader/0.2",
        "Connection": "close",
    })

    return session


def should_keep(name: str) -> bool:
    lower = name.lower()

    if lower.endswith("specification.json"):
        return True

    if SAVE_SEGMENTATION and lower.endswith("sim_segmentation.txt"):
        return True

    return False


def safe_output_path(member_name: str) -> Path:
    """
    防止 tar path traversal，同时尽量保留原目录结构。
    """
    parts = []
    for p in Path(member_name).parts:
        if p in ("", ".", ".."):
            continue
        parts.append(p)

    return OUT_DIR.joinpath(*parts)


def main():
    session = make_session()

    # Nextcloud public share 的定向下载接口
    url = f"https://libdrive.ethz.ch/index.php/s/{SHARE_TOKEN}/download"

    params = {
        "path": REMOTE_DIR,
        "files": REMOTE_FILE,
    }

    print("Downloading from:")
    print(url)
    print("Params:", params)
    print()

    with session.get(
        url,
        params=params,
        stream=True,
        timeout=(10, 300),
    ) as r:
        r.raise_for_status()

        content_type = r.headers.get("Content-Type", "")
        total = int(r.headers.get("Content-Length", "0") or 0)

        print("HTTP status:", r.status_code)
        print("Content-Type:", content_type)
        if total:
            print(f"Content-Length: {total / (1024 ** 3):.2f} GB")
        print()

        # 如果返回 HTML，通常说明 URL 不对、权限不对或服务器返回了网页而不是 tar.gz
        if "text/html" in content_type.lower():
            preview = r.raw.read(500)
            print("Server returned HTML instead of tar.gz. Preview:")
            print(preview.decode("utf-8", errors="ignore"))
            return

        progress = tqdm(
            total=total if total else None,
            unit="B",
            unit_scale=True,
            desc=f"{BATCH_NAME}/default_body/data.tar.gz",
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

                    name = member.name

                    if not should_keep(name):
                        continue

                    out_path = safe_output_path(name)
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

                    if name.lower().endswith("specification.json"):
                        specs += 1

                    if MAX_SPECS is not None and specs >= MAX_SPECS:
                        print(f"\nReached MAX_SPECS={MAX_SPECS}. Stop early.")
                        break

        finally:
            progress.close()

    print()
    print(f"Done. Saved files: {kept}")
    print(f"Saved specification.json files: {specs}")
    print(f"Output dir: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()