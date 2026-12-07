"""Run the actual Terrain Studio UI through headless Chrome against a local fixture."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heightmap_image.studio_server import StudioRequest, StudioServer


# Loaded only on the disposable test server, after the production script.
HARNESS = """
(async () => {
  const el = id => document.getElementById(id);
  const check = (ok, reason) => { if (!ok) throw new Error(reason); };
  async function until(test, message) {
    const stop = Date.now() + 10000;
    while (!test()) {
      if (Date.now() > stop) throw new Error(message + ' | ' + el('feedback').textContent);
      await new Promise(done => setTimeout(done, 25));
    }
  }
  const notify = result => fetch('/test-result', {method:'POST', body:JSON.stringify(result)});
  try {
    await until(() => el('status-dot').classList.contains('ready'), 'Model never connected');
    check(el('download').pathname === '/example-unity.zip', 'Missing sample export');
    const example = await fetch(el('download').href);
    check(example.ok && (await example.arrayBuffer()).byteLength > 1000, 'Sample ZIP unavailable');
    el('load-example').click();
    await until(() => !el('predict').disabled, 'Sample did not become the first view');
    check(!el('download').hasAttribute('href'), 'Sample export still active on a changed form');
    el('predict').click();
    await until(() => el('download').pathname?.startsWith('/api/download/'), 'Single-view prediction failed');
    check(el('map-controls').hidden, 'Single-view spread should be hidden');

    const canvas = document.createElement('canvas');
    canvas.width = 28; canvas.height = 40;
    canvas.getContext('2d').fillRect(4, 0, 10, 40);
    const blob = await new Promise(done => canvas.toBlob(done, 'image/png'));
    const transfer = new DataTransfer();
    transfer.items.add(new File([blob], 'second.png', {type:'image/png'}));
    el('files').files = transfer.files;
    el('files').dispatchEvent(new Event('change', {bubbles:true}));
    await until(() => document.querySelectorAll('#view-list select').length === 2, 'Second upload missing');
    check(el('predict').disabled && !el('download').hasAttribute('href'), 'Heading or stale export guard broken');
    const heading = document.querySelectorAll('#view-list select')[1];
    heading.value = 'E'; heading.dispatchEvent(new Event('change'));
    check(!el('predict').disabled, 'Valid two-view request is disabled');
    el('predict').click();
    await until(() => !el('map-controls').hidden, 'Two-view prediction failed');
    const fused = el('map-image').src;
    el('layer').value = 'spread'; el('layer').dispatchEvent(new Event('change'));
    await el('map-image').decode();
    check(el('map-image').src !== fused && el('legend').textContent.includes('95'), 'Spread image or legend missing');
    el('layer').value = '1'; el('layer').dispatchEvent(new Event('change'));
    check(el('map-image').alt.includes('second.png'), 'Individual view not accessible');
    const href = el('download').pathname;
    const response = await fetch(href);
    check(response.ok && response.headers.get('Content-Disposition').includes('attachment'), 'Invalid download');
    const bytes = new Uint8Array(await response.arrayBuffer());
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    el('extent').value = '4096'; el('extent').dispatchEvent(new Event('input'));
    check(!el('download').hasAttribute('href') && el('map-controls').hidden, 'Stale output on edit');
    await notify({url:href, sha256:[...digest].map(x=>x.toString(16).padStart(2,'0')).join('')});
  } catch (error) { await notify({error:String(error.stack || error)}); }
})();
"""


class TestRequest(StudioRequest):
    def do_GET(self):
        if self.path == "/":
            page = (self.server.static_dir / "index.html").read_text(encoding="utf-8")
            page = page.replace("</head>", '<script src="/test-driver.js" defer></script></head>')
            self.send_bytes(200, page.encode(), "text/html; charset=utf-8")
        elif self.path == "/test-driver.js":
            self.send_bytes(200, HARNESS.encode(), "text/javascript")
        else:
            super().do_GET()

    def do_POST(self):
        if self.path != "/test-result":
            return super().do_POST()
        self.server.result = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_json(200, {})
        self.server.finished.set()


def run(chrome):
    status = {"model": "browser-fixture", "profile": "smoke", "device": "cpu", "checkpoint_sha256": "0"*64,
              "image_size": 32, "native_size": 32, "default_extent_m": 1024., "max_views": 4}
    def predict(image, extent):
        return np.arange(32**2, dtype=np.float32).reshape(32, 32) / 4 + image.mean() * 20 - 64

    with TemporaryDirectory(prefix="terrain-browser-") as temp, StudioServer(
            0, ROOT / "web/terrain-studio", status, predict) as server:
        server.RequestHandlerClass = TestRequest
        server.finished = Event()
        url = f"http://127.0.0.1:{server.server_port}/"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with subprocess.Popen([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
                                   "--no-first-run", f"--user-data-dir={temp}", url], stdout=subprocess.DEVNULL) as browser:
                try:
                    deadline = monotonic() + 55
                    while not server.finished.wait(.25):
                        if browser.poll() is not None or monotonic() > deadline:
                            raise RuntimeError(f"Browser exited or timed out (return code {browser.poll()})")
                    if "error" in server.result:
                        raise AssertionError(server.result["error"])
                    archive = server.downloads[server.result["url"].split("/")[-1]]
                    assert hashlib.sha256(archive).hexdigest() == server.result["sha256"]
                    with ZipFile(BytesIO(archive)) as z:
                        assert z.testzip() is None
                        assert len(z.read("heightmap.raw")) == 33 * 33 * 2
                        receipt = json.loads(z.read("generation.json"))
                        assert [(r["name"], r["heading"]) for r in receipt["views"]] == [
                            ("Остров — пример.png", "N"), ("second.png", "E")]
                        assert "spread_m.npy" in z.namelist()
                    print("Browser passed: example, input file, direction, prediction, layers, ZIP, stale export.")
                finally:
                    browser.terminate()
                    try:
                        browser.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        browser.kill()
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome", help="Path to a Chrome or Chromium binary")
    args = parser.parse_args()
    binary = args.chrome or next((p for name in ("google-chrome", "chromium", "chromium-browser")
                                  if (p := shutil.which(name))), None)
    if not binary:
        parser.error("Chrome/Chromium is required for this browser test.")
    run(binary)
