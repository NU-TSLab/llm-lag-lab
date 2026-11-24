"""11/17（前回）のデータを管理者画面で閲覧するためのサイト（閲覧専用）。
既存の app_v3.py をそのまま使い、設定だけ config_viewer.json に差し替える。
- DB: viewer_v3_20261117/data/experiment.db（raw_data の写しのコピー。本番・写しには触らない）
- 閲覧以外の操作（削除・除外・再推定・RAG評価・参加者の登録やチャット）は 403 で止める
- 本番とログインが混ざらないよう、Cookie 名と secret_key を別にする
- 5052 で待ち受け、このマシン（127.0.0.1）と研究室の LAN（<SERVER_IP>/24）からの接続だけを受け付ける
"""
import ipaddress, os, secrets, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
os.environ["EXP_CONFIG"] = os.path.join(HERE, "config_viewer.json")
if not os.getenv("EXP_ADMIN_PASSWORD"):
    with open(os.path.join(TS, "public_access", "admin_password.txt")) as f:
        os.environ["EXP_ADMIN_PASSWORD"] = f.read().strip()
sys.path.insert(0, TS)
from flask import jsonify, request  # noqa: E402
import app_v3  # noqa: E402

app = app_v3.create_app()
app.secret_key = secrets.token_hex(32)
app.config["SESSION_COOKIE_NAME"] = "viewer_v3_20261117_session"

ALLOW_POST = {"/admin/login", "/admin/logout"}

ALLOW_NETS = [ipaddress.ip_network(n) for n in os.getenv("VIEWER_ALLOW", "127.0.0.1/32,<SERVER_IP>/24").split(",")]

@app.before_request
def read_only():
    try:
        ip = ipaddress.ip_address(request.remote_addr or "")
    except ValueError:
        ip = None
    if ip is None or not any(ip in n for n in ALLOW_NETS):
        return jsonify({"error": "このサイトは研究室の LAN からだけ開けます"}), 403
    p = request.path
    if request.method in ("GET", "HEAD"):
        if p == "/" or p.startswith(("/admin", "/api/admin", "/static")):
            return None
        return jsonify({"error": "閲覧専用のサイトです（11/17 のデータ）"}), 403
    if p in ALLOW_POST:
        return None
    return jsonify({"error": "閲覧専用のサイトのため、この操作はできません"}), 403

if __name__ == "__main__":
    port = int(os.getenv("VIEWER_PORT", "5052"))
    host = os.getenv("VIEWER_HOST", "0.0.0.0")
    print(f"▶️ 閲覧専用サイト（11/17 のデータ）: http://<SERVER_IP>:{port}/admin （このマシンからは http://127.0.0.1:{port}/admin）")
    app.run(host=host, port=port, threaded=True)
