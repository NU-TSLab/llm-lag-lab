#!/usr/bin/env python3
# ▶️ update_qr.py（2026-11-17）：ポスター（participant_request.html）の QR コードと URL を、public_access/public_url.txt の URL に差し替える
# - トンネルの URL は start_public.sh を起動し直すたびに変わるので、そのたびにこれを実行してから PDF を作り直す
#   使い方: ../../rakuten-env/bin/python update_qr.py   （そのあと PDF を作り直す）
import html, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PA = os.path.join(os.path.dirname(HERE), "public_access")
sys.path.insert(0, os.path.join(PA, "vendor"))
import segno  # noqa: E402

url = open(os.path.join(PA, "public_url.txt")).read().strip()
q = segno.make(url, error="m")
n = q.symbol_size(scale=1, border=2)[0]
path = re.search(r'd="([^"]+)"', q.svg_inline(scale=1, border=2)).group(1)
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n} {n}" width="100%" height="100%" shape-rendering="crispEdges">'
       f'<rect width="{n}" height="{n}" fill="#fff"/><path stroke="#000" d="{path}"/></svg>')
p = os.path.join(HERE, "participant_request.html")
s = open(p).read()
qr_block = f'<!--QR-->\n    <div class="qr" style="border:none">{svg}</div>\n    <!--/QR-->'
url_block = f'<!--URL--><div>URL：<b style="font-size:10pt">{html.escape(url)}</b></div><!--/URL-->'
s, a = re.subn(r'<!--QR-->.*?<!--/QR-->|<div class="qr">QR コード</div>', lambda m: qr_block, s, count=1, flags=re.S)
s, b = re.subn(r'<!--URL-->.*?<!--/URL-->|<div>URL：<span class="blank"></span></div>', lambda m: url_block, s, count=1, flags=re.S)
assert a == 1 and b == 1, (a, b)
open(p, "w").write(s)
print("QR・URL を差し替えました:", url)
