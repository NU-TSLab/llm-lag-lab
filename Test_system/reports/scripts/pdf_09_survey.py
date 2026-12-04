"""reports/09_アンケート集計結果.md を、見やすい A4 の PDF にする（2026-12-04）。
- HTML を経由し、Firefox のヘッドレスで印刷する（handbook/md_to_pdf_img.py と同じ仕組み。そのファイルは変えない）
- 日本語の改行：単語の途中で折り返さないよう、文節の切れ目（ひらがな→漢字・カタカナ、句読点のあと、かっこの前）にだけ
  改行できる位置（<wbr>）を入れ、それ以外では改行しない（word-break: keep-all）。長すぎるときだけどこでも折り返す
- 表・図・見出しは <div class="keep"> で囲んだ単位で、ページの途中で切らない
使い方：Test_system で ../rakuten-env/bin/python reports/scripts/pdf_09_survey.py [Markdown のパス（省略すると 09）]
→ reports/09_アンケート集計結果.html と .pdf（同じ名前のものは作り直す）
"""
import base64, html, json, pathlib, re, socket, subprocess, sys, time, urllib.request
from markdown_it import MarkdownIt

REP = pathlib.Path(__file__).resolve().parents[1]
SRC = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else REP / "09_アンケート集計結果.md"  # 引数で別の Markdown も PDF にできる
DST = SRC.with_suffix(".pdf")
HTML = SRC.with_suffix(".html")

HIRA = re.compile(r"[ぁ-ゟ]")
CLOSE = set("、。，．）」』】〕〉》：；！？%％・ー")
OPEN = set("（「『【〔〈《")
AFTER = set("、。）」』】〕：・")


def phrase_wbr(text):
    """文節の切れ目に <wbr> を入れる（text は HTML のエスケープを外した文字列）"""
    out = []
    for i, ch in enumerate(text):
        if i:
            a = text[i - 1]
            ok = False
            if a in AFTER and ch not in CLOSE:
                ok = True
            elif HIRA.match(a) and not HIRA.match(ch) and ch not in CLOSE and ch != " ":
                ok = True
            elif ch in OPEN and a not in OPEN and a != " ":
                ok = True
            if ok:
                out.append("<wbr>")
        out.append(html.escape(ch, quote=False))
    s = "".join(out)
    s = re.sub(r"(\d) (?=[^\x00-\x7f])", "\\1&nbsp;", s)   # 「27 人」「9 項目」を分けない
    s = re.sub(r" = ", "&nbsp;=&nbsp;", s)                    # 「p = 0.05」を分けない
    return s


def add_wbr(body):
    parts = re.split(r"(<[^>]+>)", body)
    skip = 0
    for i, p in enumerate(parts):
        if p.startswith("<"):
            if re.match(r"<(style|script|title)\b", p): skip += 1
            elif re.match(r"</(style|script|title)>", p): skip -= 1
            continue
        if p and not skip:
            parts[i] = phrase_wbr(html.unescape(p))
    return "".join(parts)


md = MarkdownIt("commonmark", {"html": True}).enable("table")
text = SRC.read_text(encoding="utf-8")
body = add_wbr(md.render(text))
title = next((l.lstrip("# ").strip() for l in text.splitlines() if l.startswith("# ")), SRC.stem)

CSS = """
@page { size: A4; margin: 15mm 15mm; }
html,body{margin:0;background:#fff;color:#1d2430}
body{font-family:"Noto Sans CJK JP","Noto Sans JP",sans-serif;font-size:9.6pt;line-height:1.75;
     word-break:keep-all;overflow-wrap:anywhere;line-break:strict;orphans:3;widows:3}
h1{font-size:17pt;line-height:1.35;margin:0 0 2mm;padding-bottom:2mm;border-bottom:3px solid #1f5f8b}
.sub{color:#5b6672;font-size:8.6pt;margin:0 0 5mm}
h2{font-size:13pt;margin:7mm 0 3mm;padding:1.3mm 3mm;background:#1f5f8b;color:#fff;border-radius:3px;break-after:avoid}
h3{font-size:10.8pt;margin:5mm 0 2mm;padding-left:2.5mm;border-left:4px solid #1f5f8b;break-after:avoid}
p{margin:0 0 2.4mm} ul,ol{margin:0 0 3mm;padding-left:6mm} li{margin:0 0 1.2mm;break-inside:avoid}
.keep{break-inside:avoid;page-break-inside:avoid}
.pb{break-before:page;page-break-before:always;height:0}
.lab{display:inline-block;font-weight:700;font-size:8.8pt;padding:0 2.2mm;border-radius:2px;margin:1mm 0 1.2mm}
.lab.d{background:#e6eef5;color:#1f5f8b} .lab.i{background:#fdf0e6;color:#9a4a12}
table{width:100%;border-collapse:collapse;margin:1.5mm 0 3mm;font-size:8.8pt;line-height:1.5}
tr{break-inside:avoid} thead{display:table-header-group}
th,td{border:1px solid #cfd6de;padding:1.3mm 1.8mm;vertical-align:middle;text-align:left}
th{background:#eef3f7;font-weight:700}
td.n,th.n{text-align:center;white-space:nowrap}
tbody tr:nth-child(even) td{background:#fafbfc}
.note{font-size:8.6pt;color:#4a5562;margin:0 0 3mm}
.fig{margin:1mm 0 3mm;text-align:center}
.fig img{max-width:100%}
small{font-size:8pt;color:#5b6672}
strong{color:#0f3f63}
.ex{border:1px solid #d5dde6;border-radius:4px;margin:2mm 0 3.5mm;padding:2mm 3mm;background:#fbfcfd}
.exh{font-weight:700;font-size:9pt;color:#1f5f8b;margin-bottom:1mm} .exh small{font-weight:400}
.q,.a{font-size:9pt;line-height:1.65;margin:.6mm 0} .q b,.a b{display:inline-block;font-size:8pt;color:#fff;border-radius:2px;padding:0 1.6mm;margin-right:2mm}
.q b{background:#7a8794} .a b{background:#1f5f8b}
.exn{font-size:8.6pt;color:#7a3d10;margin-top:1.2mm;padding-top:1.2mm;border-top:1px dashed #d5dde6}
.quote{font-size:9pt;background:#f6f8fa;border-left:4px solid #9fb6c8;padding:2mm 3mm}
"""
page = (f'<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
        f'<style>{CSS}</style></head><body>{body}</body></html>')
HTML.write_text(page, encoding="utf-8")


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
        call(base, "POST", f"/session/{sid}/url", {"url": HTML.as_uri()})
        time.sleep(1.5)
        pdf = call(base, "POST", f"/session/{sid}/print", {"background": True, "shrinkToFit": False, "page": {"width": 21.0, "height": 29.7},
                                                           "margin": {"top": 1.5, "bottom": 1.5, "left": 1.5, "right": 1.5}})["value"]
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
