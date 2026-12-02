"""差し替えた 6 問（traffic-v7.1：V7-T1-02・T1-04・T2-07・T2-08・T2-13・T2-15）を、参加者が聞きそうな言い方で
テスト用サーバー（3102、model_server_v10）に両条件で聞き、答えの手がかりが得られるかを確かめる（2026-12-02）。
結果は answerability_v7_1.txt（このスクリプトの出力をそのまま保存したもの）。
Test_system で ../rakuten-env/bin/python experiment_v7_20261202/5_verification_20261202/run_answerability_v7_1.py > …/answerability_v7_1.txt"""
import json
import urllib.request

Q = [("V7-T1-02", "突然変異の研究は、なぜ早い世代で収束させたかったの？"), ("V7-T1-02", "突然変異に注目した研究の目的は？"),
     ("V7-T1-04", "提案手法1（無停止オフセットパターン）の結果はどうだった？"),
     ("V7-T1-04", "最初の候補を作る研究で、止まらずに通れるパターンから始める方法はうまくいった？ばらつきは？"),
     ("V7-T2-07", "車の列を予測する研究で、コンピュータの中にどんな道路を作ったの？"), ("V7-T2-07", "予測の研究のシミュレーションの道路はどんなもの？"),
     ("V7-T2-08", "適応型GAの研究では、車の量が変わる場面をどうやって試したの？"),
     ("V7-T2-08", "前の結果を引き継いで探す方法は、どんな交通量の変化で確かめた？"),
     ("V7-T2-13", "スプリットの影響が大きいと考えたのはなぜ？"), ("V7-T2-13", "既定パラメータの研究で、スプリットを50%にするとどうなるの？"),
     ("V7-T2-15", "DQNってどういう仕組み？ε-greedyや割引率について教えて"), ("V7-T2-15", "DQNの研究で、AIはどうやって行動を選ぶの？")]

for iid, q in Q:
    for cond in ("without", "with"):
        req = urllib.request.Request("http://127.0.0.1:3102/query", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"history": [{"role": "user", "content": q}], "condition": cond}).encode())
        r = json.load(urllib.request.urlopen(req, timeout=300))
        c = {k: v for k, v in (r.get("v10_check") or {}).items() if v is True}
        print(f"[{iid} {cond} {r.get('comprehension')}] {q} {list(c)}\n   {r['response'].replace(chr(10), ' ')}", flush=True)
