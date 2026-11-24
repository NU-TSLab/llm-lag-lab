"""実験の手引き.html を PDF にする。geckodriver（WebDriver）経由で Firefox のヘッドレスで印刷する。
使い方: python make_pdf.py   → 同じフォルダに 実験の手引き.pdf を作る（既にあれば上書き）。
geckodriver は 127.0.0.1 の空いているポートで一時的に起動し、終わったらそのプロセスだけを止める。"""
import base64, os, socket, subprocess, sys, time, urllib.request, json, pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "実験の手引き.html"
DST = HERE / "実験の手引き.pdf"


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def call(base, method, path, body=None):
    req = urllib.request.Request(base + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


port = free_port()
gd = subprocess.Popen(["geckodriver", "--host", "127.0.0.1", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = f"http://127.0.0.1:{port}"
try:
    for _ in range(50):
        try:
            call(base, "GET", "/status"); break
        except Exception:
            time.sleep(0.2)
    sid = call(base, "POST", "/session", {"capabilities": {"alwaysMatch": {"moz:firefoxOptions": {"args": ["-headless"]}}}})["value"]["sessionId"]
    try:
        call(base, "POST", f"/session/{sid}/url", {"url": SRC.as_uri()})
        time.sleep(1.5)  # フォントの読み込みを待つ
        pdf = call(base, "POST", f"/session/{sid}/print", {
            "background": True, "shrinkToFit": False, "orientation": "portrait",
            "page": {"width": 21.0, "height": 29.7},
            "margin": {"top": 1.5, "bottom": 1.5, "left": 1.4, "right": 1.4}})["value"]
        DST.write_bytes(base64.b64decode(pdf))
        print(DST)
    finally:
        call(base, "DELETE", f"/session/{sid}")
finally:
    gd.terminate()
    try:
        gd.wait(timeout=10)
    except subprocess.TimeoutExpired:
        gd.kill()
