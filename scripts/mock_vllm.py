"""سرور ماک vLLM برای تستpipeline بدون GPU.

فقط POST /v1/chat/completions را با پاسخی OpenAI-compatible شبیه‌سازی
می‌کند. عمداً خروجی را داخل fence کد و با فرمت نیمه‌خراب برمی‌گرداند
تا پارسر/ترمیم‌کننده‌ی schema هم تست شود.

اجرا:  python scripts/mock_vllm.py [port]     (پیش‌فرض 8123)
سپس در .env:  VLLM_BASE_URL=http://127.0.0.1:8123/v1
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8123

# پاسخ شبیه‌سازی‌شده‌ی مدل بینایی (با fence و کامای اضافه، مثل خروجی واقعی مدل‌ها)
MOCK_CONTENT = """```json
{
  "نام": "علی",
  "نام خانوادگی": "رضایی",
  "نام پدر": "محمد",
  "شماره ملی": "0073351271",
  "تاریخ تولد": "1362/07/15",
  "پایان اعتبار": "1402/07/15",
}
```"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # لاگ کوتاه
        sys.stderr.write("[mock-vllm] " + (fmt % args) + "\n")

    def do_GET(self):  # /v1/models برای بررسی سلامت
        if self.path.rstrip("/").endswith("/models"):
            body = json.dumps({"object": "list", "data": [{"id": "mock-vision", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        # تأیید اینکه تصویر واقعاً به‌صورت data URL ارسال شده
        has_image = any(
            part.get("type") == "image_url"
            for msg in payload.get("messages", [])
            for part in (msg.get("content") or [])
            if isinstance(part, dict)
        )
        response = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 0,
            "model": payload.get("model", "mock-vision"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": MOCK_CONTENT},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 60, "total_tokens": 160},
        }
        body = json.dumps(response, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        sys.stderr.write(f"[mock-vllm] request with image_url: {has_image}\n")


if __name__ == "__main__":
    print(f"mock vLLM listening on http://127.0.0.1:{PORT}/v1")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()