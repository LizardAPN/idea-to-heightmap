"""Loopback-only HTTP transport for Terrain Studio, using the Python standard library."""
from __future__ import annotations

from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import sys
from threading import Lock
from urllib.parse import urlsplit

from .terrain_studio import generate

MAX_BODY = 44 * 1024 * 1024
MAX_EXPORTS = 4
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/styles.css": ("styles.css", "text/css; charset=utf-8"),
          "/example-view.png": ("example-view.png", "image/png"),
          "/example-relief.png": ("example-relief.png", "image/png"),
          "/example-unity.zip": ("example-unity.zip", "application/zip")}


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, static_dir, status, predict):
        super().__init__(("127.0.0.1", port), StudioRequest)
        self.static_dir = Path(static_dir)
        self.model_status = status
        self.predict = predict
        self.busy = Lock()
        self.downloads_lock = Lock()
        self.downloads = OrderedDict()

    def remember(self, archive):
        key = secrets.token_hex(16)
        with self.downloads_lock:
            self.downloads[key] = archive
            if len(self.downloads) > MAX_EXPORTS:
                self.downloads.popitem(last=False)
        return f"/api/download/{key}"


class StudioRequest(BaseHTTPRequestHandler):
    server_version = "TerrainStudio/1"

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def send_bytes(self, code, data, media_type, *, filename=None):
        self.send_response(code)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, status, obj):
        self.send_bytes(status, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(),
                        "application/json; charset=utf-8")

    def local_request(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        allowed = {f"localhost:{port}", f"127.0.0.1:{port}"}
        if port == 80:
            allowed.update(("127.0.0.1", "localhost"))
        origin = self.headers.get("Origin")
        if host not in allowed or (origin and origin != f"http://{host}"):
            self.send_json(403, {"error": "Откройте Terrain Studio на localhost в этом браузере."})
            return False
        return True

    def do_GET(self):
        if not self.local_request():
            return
        route = urlsplit(self.path).path
        if route == "/api/status":
            self.send_json(200, self.server.model_status)
        elif route in ASSETS:
            name, mime = ASSETS[route]
            asset = self.server.static_dir / name
            if asset.is_file():
                self.send_bytes(200, asset.read_bytes(), mime)
            else:
                self.send_json(404, {"error": "Файл интерфейса отсутствует в рабочей копии."})
        elif match := re.fullmatch(r"/api/download/([0-9a-f]{32})", route):
            with self.server.downloads_lock:
                archive = self.server.downloads.get(match[1])
            if archive is None:
                self.send_json(404, {"error": "Этот экспорт больше не хранится. Создайте карту повторно."})
            else:
                self.send_bytes(200, archive, "application/zip", filename=f"terrain-{match[1][:8]}.zip")
        else:
            self.send_json(404, {"error": "Адрес не найден."})

    def do_POST(self):
        if not self.local_request():
            return
        if self.path != "/api/predict":
            self.send_json(404, {"error": "Адрес не найден."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Запрос должен быть в формате application/json."})
            return
        size = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,10}", size) or not 0 < int(size) <= MAX_BODY:
            self.send_json(413, {"error": "Пакет изображений должен занимать до 44 МиБ в JSON."})
            return
        if not self.server.busy.acquire(blocking=False):
            self.send_json(429, {"error": "Модель занята. Дождитесь текущего результата и повторите запрос."})
            return
        try:
            data = self.rfile.read(int(size))
            if len(data) != int(size):
                raise ValueError("Тело запроса получено не полностью.")
            result, archive = generate(json.loads(data), self.server.model_status, self.server.predict)
            result["download_url"] = self.server.remember(archive)
            self.send_json(200, result)
        except (ValueError, RecursionError) as exc:
            self.send_json(400, {"error": f"Не удалось обработать запрос. {exc}"})
        except TimeoutError:
            self.send_json(408, {"error": "Истекло время загрузки изображений."})
        except Exception as exc:
            print(f"Terrain Studio: {type(exc).__name__}: {exc}", file=sys.stderr)
            self.send_json(500, {"error": "Не удалось построить рельеф. Подробности в терминале Terrain Studio."})
        finally:
            self.server.busy.release()
