"""تست endpoint ویدیو: ویدیوی مصنوعی -> /extract/video -> خروجی JSON فریم‌به‌فریم.

نیاز به سرور ماک روی پورت 8125:  python scripts/mock_vllm.py 8125
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="nid_video_"))
os.environ["DATA_DIR"] = str(_tmp)
os.environ["DATABASE_PATH"] = str(_tmp / "video.db")
os.environ["VLLM_BASE_URL"] = "http://127.0.0.1:8125/v1"
os.environ.setdefault("VLLM_MODEL", "mock-vision")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.api import app  # noqa: E402


def make_video(path: Path, seconds: float = 3.0, fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    assert writer.isOpened(), "VideoWriter باز نشد"
    for i in range(int(seconds * fps)):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:] = (30, 30 + (i * 5) % 200, 30)
        cv2.putText(frame, f"frame {i}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def main() -> int:
    video_path = _tmp / "test_clip.mp4"
    make_video(video_path)
    print(f"ویدیوی تست ساخته شد: {video_path.stat().st_size} bytes")

    c = TestClient(app)
    with open(video_path, "rb") as f:
        r = c.post(
            "/extract/video",
            files={"file": ("test_clip.mp4", f, "video/mp4")},
            data={"every_seconds": "1.0"},
        )
    assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
    data = r.json()
    assert data["frames"] >= 2, data
    for res in data["results"]:
        assert res.get("status", "success") != "failed", res
        assert res["card"]["نام"] == "علی", res
        assert res["output"].endswith(".json"), res
    print(f"frames processed: {data['frames']}")
    print(f"video saved as:   {data['video']}")
    print(f"first result:     {data['results'][0]['image']}")
    print(f"card:             {data['results'][0]['card']}")

    # تست محدودسازی تعداد فریم
    with open(video_path, "rb") as f:
        r2 = c.post(
            "/extract/video",
            files={"file": ("test_clip.mp4", f, "video/mp4")},
            data={"every_seconds": "0.5", "max_frames": "2"},
        )
    assert r2.status_code == 200 and r2.json()["frames"] == 2, r2.text[:300]
    print("max_frames cap: OK (2 frames)")
    print("VIDEO API TEST OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())