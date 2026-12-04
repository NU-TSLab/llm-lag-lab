"""完了した参加者（11/17・11/19、phase = done）を、管理者画面で分析するためのサイト（2026-12-04）。
- 本番と同じ app_v6.py の管理者画面をそのまま使い、DB だけを build_done_db.py で作った data/done_*.db（いちばん新しいもの）に差し替える
  （使う DB は VIEWER_DB で指定もできる）。設定は config_v6.json を読み、DB・モデルサーバー・参加者の登録だけを変えて logs/config_effective.json に書く
- できること：一覧・参加者ごとの詳細・比較・統計・分析・時間の記録・CSV の書き出し、除外の切り替え、発話の種類を人が直すこと
  （書き込むのは data/done_*.db だけ。元の DB には触らない）
- 止めること：参加者の登録・チャット、削除、LLM を呼ぶ処理（RAG 評価・再推定・発話の自動分析）→ 403
- 本番とログインが混ざらないよう、Cookie 名と secret_key を別にする
- 5054 で待ち受け、このマシン（127.0.0.1）と研究室の LAN（<SERVER_IP>/24）からの接続だけを受け付ける
"""
import glob, ipaddress, json, os, secrets, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
db_path = os.getenv("VIEWER_DB") or (sorted(glob.glob(os.path.join(HERE, "data", "done_*.db"))) or [None])[-1]
assert db_path and os.path.exists(db_path), "data/done_*.db がありません。先に build_done_db.py を実行してください"
db_path = os.path.abspath(db_path)
assert os.path.dirname(db_path) == os.path.join(HERE, "data"), "このサイトは viewer_done_20261204/data の DB だけを開きます"

with open(os.path.join(TS, "config_v6.json"), encoding="utf-8") as f:
    cfg = json.load(f)
cfg.update({"db_path": db_path, "model_server_url": "http://127.0.0.1:9", "allow_self_registration": False,
            "_viewer_done_note": "viewer_done_20261204/run_viewer.py が config_v6.json から作った設定。完了した参加者だけの DB を閲覧・分析する"})
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
eff = os.path.join(HERE, "logs", "config_effective.json")
with open(eff, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)
os.environ["EXP_CONFIG"] = eff
if not os.getenv("EXP_ADMIN_PASSWORD"):
    with open(os.path.join(TS, "public_access", "admin_password.txt")) as f:
        os.environ["EXP_ADMIN_PASSWORD"] = f.read().strip()
sys.path.insert(0, TS)
from flask import jsonify, request  # noqa: E402
import app_v6  # noqa: E402

app = app_v6.create_app()
app.secret_key = secrets.token_hex(32)
app.config["SESSION_COOKIE_NAME"] = "viewer_done_20261204_session"

ALLOW_POST = ("/admin/login", "/admin/logout")
ALLOW_WRITE_PREFIX = ("/api/admin/participants/", "/api/admin/exchanges/")  # 除外の切り替え・発話の種類の手直し
ALLOW_NETS = [ipaddress.ip_network(n) for n in os.getenv("VIEWER_ALLOW", "127.0.0.1/32,<SERVER_IP>/24").split(",")]


@app.before_request
def guard():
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
        return jsonify({"error": "分析用のサイトです（完了した参加者のデータ）。参加者の画面は使えません"}), 403
    if request.method == "POST" and (p in ALLOW_POST or (p.startswith(ALLOW_WRITE_PREFIX) and p.endswith(("/exclude", "/turn_type")))):
        return None
    return jsonify({"error": "分析用のサイトのため、この操作はできません（削除・登録・LLM を呼ぶ処理は止めています）"}), 403


if __name__ == "__main__":
    port = int(os.getenv("VIEWER_PORT", "5054"))
    assert port not in (5050, 5052, 3101), "本番・既存のサイトのポートでは起動しない"
    print(f"▶️ 分析用サイト（完了した参加者）DB={db_path}")
    print(f"   http://<SERVER_IP>:{port}/admin （このマシンからは http://127.0.0.1:{port}/admin）")
    app.run(host=os.getenv("VIEWER_HOST", "0.0.0.0"), port=port, threaded=True)
