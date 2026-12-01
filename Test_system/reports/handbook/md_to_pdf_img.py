"""Markdown を A4 の PDF にする（HTML を経由し、Firefox のヘッドレスで印刷）。
使い方: python md_to_pdf.py <入力.md> [出力.pdf]
- 出力の既定は、入力と同じ場所・同じ名前の .pdf。途中の HTML も同じ場所に .html で残す（見た目の確認用）
- geckodriver は 127.0.0.1 の空いているポートで一時的に起動し、終わったらそのプロセスだけを止める"""
import base64, html, json, pathlib, socket, subprocess, sys, time, urllib.request
from markdown_it import MarkdownIt

src = pathlib.Path(sys.argv[1]).resolve()
dst = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else src.with_suffix(".pdf")
md = MarkdownIt("commonmark", {"html": True}).enable("table")
body = md.render(src.read_text(encoding="utf-8"))
title = next((l.lstrip("# ").strip() for l in src.read_text(encoding="utf-8").splitlines() if l.startswith("# ")), src.stem)
CSS = """
@page { size: A4; margin: 15mm 14mm; }
html,body{margin:0;background:#fff;color:#1d2430}
body{font-family:"Noto Sans CJK JP","Noto Sans JP",sans-serif;font-size:9.8pt;line-height:1.7}
h1{font-size:17pt;line-height:1.35;margin:0 0 4mm;padding-bottom:2mm;border-bottom:3px solid #1f5f8b}
h2{font-size:13.5pt;margin:8mm 0 3mm;padding:1.2mm 3mm;background:#1f5f8b;color:#fff;border-radius:3px;break-after:avoid}
h3{font-size:11.2pt;margin:6mm 0 2mm;padding-left:2.5mm;border-left:4px solid #1f5f8b;break-after:avoid}
h4{font-size:10.2pt;margin:4mm 0 1.5mm;break-after:avoid}
p{margin:0 0 2.4mm} ul,ol{margin:0 0 2.6mm;padding-left:6mm} li{margin:0 0 .9mm}
table{width:100%;border-collapse:collapse;margin:1.5mm 0 4mm;font-size:9pt}
tr{break-inside:avoid} th,td{border:1px solid #cfd6de;padding:1.4mm 2mm;vertical-align:top;text-align:left}
th{background:#eef3f7}
blockquote{margin:2mm 0 3.5mm;padding:2mm 4mm;background:#f6f8fa;border-left:4px solid #9fb6c8;break-inside:avoid}
blockquote p{margin:0 0 1.2mm}
pre{background:#f6f8fa;border:1px solid #dde3e9;border-radius:4px;padding:3mm 4mm;font-family:"Noto Sans Mono CJK JP","Noto Sans CJK JP",monospace;font-size:9pt;line-height:1.55;white-space:pre-wrap;break-inside:avoid}
code{font-family:"Noto Sans Mono CJK JP",monospace;font-size:8.8pt;background:#f1f3f5;padding:0 1mm;border-radius:2px}
pre code{background:none;padding:0}
hr{border:none;border-top:1px solid #d5dbe2;margin:6mm 0}
strong{color:#0f3f63}
img{display:block;max-width:84%;max-height:95mm;margin:2mm auto 3mm;break-inside:avoid;page-break-inside:avoid}
p:has(> img){break-inside:avoid;page-break-inside:avoid;break-before:auto}
h3{break-after:avoid} h3 + p{break-after:avoid;break-inside:avoid} p:has(+ table), p:has(+ ul), p:has(+ p > img){break-after:avoid}
thead{display:table-header-group}
.pb{break-before:page;page-break-before:always;height:0}
"""
page = f'<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{CSS}</style></head><body>{body}</body></html>'
html_path = dst.with_suffix(".html")
html_path.write_text(page, encoding="utf-8")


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
        call(base, "POST", f"/session/{sid}/url", {"url": html_path.as_uri()})
        time.sleep(1.5)
        pdf = call(base, "POST", f"/session/{sid}/print", {"background": True, "shrinkToFit": False, "page": {"width": 21.0, "height": 29.7},
                                                           "margin": {"top": 1.5, "bottom": 1.5, "left": 1.4, "right": 1.4}})["value"]
        dst.write_bytes(base64.b64decode(pdf))
        print(dst)
    finally:
        call(base, "DELETE", f"/session/{sid}")
finally:
    gd.terminate()
    try:
        gd.wait(timeout=10)
    except subprocess.TimeoutExpired:
        gd.kill()
