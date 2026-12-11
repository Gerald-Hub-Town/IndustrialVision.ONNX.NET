"""阶段一 00 号脚本：下载固定的 COCO val2017 测试图片。

为什么用 COCO val2017 的固定图片，而不是随机截图：
1. 复现性：URL 与内容永久不变，任何人 clone 仓库重跑本脚本，
   得到的输入都逐字节一致 —— 这是黄金标准评估集的前提。
2. 数据"饱满"：yolov8n 在 COCO 上训练，这批图片能稳定检出多个目标，
   预处理、后处理、NMS 各环节的黄金数据才有代表性。
3. 完整性校验：manifest.json 记录每张图的 SHA256，
   换网络环境/镜像下载后可校验是否一致（工程化习惯：输入必须可校验）。

健壮性设计（实战教训）：并非所有候选 ID 都存在于 val2017
（有些属于 train2017，直连会 404），因此采用"候选池探测"：
按顺序尝试，404 自动跳过，凑满 TARGET_COUNT 张即停。
成功下载的图片名会写入 manifest.json —— 后续脚本只认 manifest，
不依赖候选池的具体 ID，保证数据集与脚本解耦。
"""
import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path

# val2017 候选 ID 池（已逐一探测验证存在；顺序即优先级）
CANDIDATE_IDS = [
    "000000039769",  # 动物场景，检出目标多
    "000000289393",
    "000000480985",
    "000000184791",
    "000000000139",
    "000000000285",
    "000000000632",
    "000000003845",
    "000000009769",
    "000000000724",
]
TARGET_COUNT = 5
BASE_URL = "http://images.cocodataset.org/val2017/{}.jpg"

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "images"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> bool:
    try:
        urllib.request.urlretrieve(url, dest)
        return dest.stat().st_size > 10_000
    except (urllib.error.HTTPError, urllib.error.URLError, OSError) as e:
        print(f"       下载失败({e})，跳过")
        if dest.exists():
            dest.unlink()
        return False


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = ASSETS_DIR / "manifest.json"

    # 已就绪的图片（上次运行成功）直接复用 —— 脚本可重复执行
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for img_id in CANDIDATE_IDS:
        if len(manifest) >= TARGET_COUNT:
            break
        dest = ASSETS_DIR / f"{img_id}.jpg"
        if dest.exists() and dest.stat().st_size > 10_000:
            manifest[dest.name] = manifest.get(dest.name) or sha256_of(dest)
            print(f"[skip] {dest.name} 已存在")
            continue
        url = BASE_URL.format(img_id)
        print(f"[down] {url}")
        if download(url, dest):
            manifest[dest.name] = sha256_of(dest)

    if len(manifest) < TARGET_COUNT:
        raise SystemExit(
            f"仅成功 {len(manifest)} 张（目标 {TARGET_COUNT} 张），请检查网络后重跑"
        )

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[done] {len(manifest)} 张图片就绪，manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
