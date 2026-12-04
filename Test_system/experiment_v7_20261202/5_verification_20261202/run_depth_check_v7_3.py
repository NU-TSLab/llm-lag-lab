"""テスト問題（traffic-v7.3）の難易度が「どのくらい詳しく聞けば答えが得られるか」に合っているかを確かめる（2026-12-04）
- ねらい（ユーザーの想定）：低 = 基本的な質問で答えられる／中 = その中間の質問で答えられる／高 = 詳細な質問をして初めて答えられる
- テスト用サーバー（3102。本番と同じ model_server_v15・混合・低の境 1.2）に、両条件（with／without）で次の 3 段階の質問をする
    基本：研究ごとに 1 つの会話で 5 問（どんな研究？→目的→方法→結果→今後の課題）。あいさつ文で勧めている聞き方
    中間：問題ごとに 1 問。その問題の論点を、専門用語を使わずに聞く（問題文を読んだ参加者が聞きそうな形。答えは含めない）
    詳細：問題ごとに 1 問。専門用語や具体的な項目を挙げて、ピンポイントで聞く（答えは含めない）
- 判定（LLM、items_v4/answerability_check.py と同じ）：回答文だけを根拠に問題を解かせ、正答と完全に一致すれば「解けた」
    段階は積み上げ：基本 → 基本＋中間 → 基本＋中間＋詳細。最初に解けた段階を、その問題の「答えが得られた深さ」とする
- 出力：depth_check_v7_3.jsonl（回答・判定のすべて）と depth_check_v7_3.txt（まとめ）
- 使い方（Test_system で。3102 に EXP_WEIGHTED_MODE=mixed EXP_WEIGHTED_LOW_MAX=1.2 の model_server_v15 を起動してから）：
    ../rakuten-env/bin/python experiment_v7_20261202/5_verification_20261202/run_depth_check_v7_3.py
"""
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(TS, "items_v4"))
import review_items as rv  # noqa: E402

URL = os.getenv("MODEL_URL", "http://127.0.0.1:3102") + "/query"
ITEMS_FILE = os.path.join(os.path.dirname(HERE), "3_test_items", "test_items_traffic_v7.json")
DATA = json.load(open(ITEMS_FILE, encoding="utf-8"))
ITEMS = {it["id"]: it for t in DATA["tests"].values() for it in t}
OUT = os.path.join(HERE, "depth_check_v7_3.jsonl")
SUMMARY = os.path.join(HERE, "depth_check_v7_3.txt")

STUDIES = {  # 論文 → 問題で使っている呼び名
    "16_0010": "道路の長さから最初の候補を作る研究",
    "16_6009": "候補の一部をランダムに変える突然変異に注目した研究",
    "16_1023": "信号待ちの車の台数を AI で予測する研究",
    "16_2023005": "AI が青の長さを決める信号の研究",
    "16_5013": "前の結果を引き継いで信号の設定を探し続ける研究",
    "16_5003": "オフセットを粗く探してから細かく探す研究",
    "16_8017": "青の割合や交差点の間の距離の影響を調べた研究",
}
BASIC = ["{name}について教えて。", "その研究の目的は何？", "どうやって確かめたの？", "結果はどうだった？", "今後の課題は？"]

# 問題ごとの 中間・詳細 の質問（答えそのものは含めない）
QS = {
    "V7-T1-01": ("道路の長さから最初の候補を作る研究では、コンピュータの中の道路はどんな条件にしたの？",
                 "初期個体群の生成を工夫した研究で、シミュレーションの路線の設定（右左折・流入・走らせた車の向き）を具体的に教えて。"),
    "V7-T1-02": ("突然変異に注目した研究は、なぜ早く答えに落ち着くことを目指したの？",
                 "突然変異の研究で、早い世代で収束させたい理由を、世代数と処理時間の関係から具体的に教えて。"),
    "V7-T1-03": ("信号待ちの車の台数を AI で予測する研究で、これから取り組むことは何？",
                 "滞留長予測の研究のむすびに書かれている今後の検討事項を、具体的に全部教えて。"),
    "V7-T1-04": ("道路の長さから最初の候補を作る研究で、止まらずに通れる信号のずれ方を候補にした方法の結果はどうだった？",
                 "無停止オフセットパターンを初期個体群にした提案手法1の平均ATTと標準偏差を、従来手法と比べて教えて。"),
    "V7-T1-05": ("オフセットを粗く探してから細かく探す研究では、探す速さをどうやって比べたの？",
                 "可変分解能の研究で、収束の速さを評価するのに使った指標を具体的に全部教えて。"),
    "V7-T2-01": ("AI が青の長さを決める信号の研究で、これから取り組むことは何？",
                 "DQNによる信号制御の研究のまとめに書かれている今後の検討事項を、具体的に全部教えて。"),
    "V7-T2-02": ("AI が青の長さを決める信号の研究では、AI をどうやって練習させたの？",
                 "DQNの信号制御の研究で、学習のエピソード数と、各エピソードの発生交通量の決め方を教えて。"),
    "V7-T2-03": ("AI が青の長さを決める信号の研究で、練習の最初に準備の時間を設けたのはなぜ？",
                 "DQNの学習で、各エピソードの最初に設けた準備時間の長さと目的を教えて。"),
    "V7-T2-04": ("信号待ちの車の台数を AI で予測する研究では、学ばせるデータをどうやって用意したの？",
                 "滞留長予測の研究で、学習データはどのシミュレータを使って、どう作成した？"),
    "V7-T2-05": ("信号待ちの車の台数を AI で予測する研究では、データを学習用と確認用にどう分けたの？",
                 "滞留長予測の研究で、学習データとテストデータの分割の仕方と比率は？"),
    "V7-T2-06": ("道路の長さから最初の候補を作る研究で、よいパターンだけにしぼったのはなぜ？",
                 "初期個体群の生成で、優良なオフセットパターンを5つ抽出した理由を論文ではどう説明している？"),
    "V7-T2-07": ("信号待ちの車の台数を AI で予測する研究では、コンピュータの中にどんな道路を作ったの？",
                 "滞留長予測の研究のモデル路線について、車線数・リンク長・道路の形を教えて。"),
    "V7-T2-08": ("前の結果を引き継いで信号の設定を探し続ける研究では、車の量をどう変えて試したの？",
                 "適応型GAの研究で、上下需要率をどう変動させて評価したか、最初の検証の条件を教えて。"),
    "V7-T2-09": ("青の割合や交差点の間の距離の影響を調べた研究では、影響をどうやって調べたの？",
                 "既定パラメータの影響を調べた研究で、オフセットをどう変えて、ATTをどう集計して比較した？"),
    "V7-T2-10": ("信号待ちの車の台数を AI で予測する研究で、予測のずれを RMSE で表したのはなぜ？",
                 "滞留長予測の研究で、評価指標にRMSEを採用した理由を論文の記述どおりに教えて。"),
    "V7-T2-11": ("信号待ちの車の台数を AI で予測する研究で、3種類のデータを混ぜてから学ばせたのはなぜ？",
                 "滞留長予測の研究で、3つの交通流パターンのデータをランダムに並び替えて入力データにした理由は？"),
    "V7-T2-12": ("AI が青の長さを決める信号の研究では、練習のあと、効果をどうやって確かめたの？",
                 "DQNの信号制御の評価で、シミュレーションの回数と、従来手法と比較した指標を教えて。"),
    "V7-T2-13": ("青の割合や交差点の間の距離の影響を調べた研究で、青の割合の影響が大きいと考えたのはなぜ？",
                 "既定パラメータの研究で、スプリットを50%に固定したときの問題点と、スプリットの影響が大きいとした理由は？"),
    "V7-T2-14": ("青の割合や交差点の間の距離の影響を調べた研究で、青の短い信号を置いたとき、場所によって結果が違ったのはなぜ？",
                 "スプリット30%を配置した検討で、交差点4〜8と10〜17でATTの改善に差が出た理由と、GA探索への示唆は？"),
    "V7-T2-15": ("AI が青の長さを決める信号の研究で使った AI は、どういう仕組みなの？",
                 "DQNの研究で、行動の選び方（ε-greedy）、Q値の求め方、割引率γの値について教えて。"),
}
assert set(QS) == set(ITEMS), set(ITEMS) ^ set(QS)


def query(history, cond):
    req = urllib.request.Request(URL, headers={"Content-Type": "application/json"},
                                 data=json.dumps({"history": history, "condition": cond}).encode())
    t = time.time()
    for k in range(2):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=300))
            return r, round(time.time() - t, 1)
        except Exception as e:  # noqa: BLE001
            if k == 1:
                return {"response": "", "error": f"{type(e).__name__}: {e}"}, round(time.time() - t, 1)
            time.sleep(5)


def judge(it, answer):
    sys_ = ("あなたは採点者です。与えられた『回答文』に書かれていることだけを根拠に、多肢選択問題を解いてください。"
            "あなた自身の知識は使わないでください。回答文から正しいと判断できない選択肢は選ばないでください。")
    user = ("［回答文］\n" + answer + "\n\n［問題］（あてはまる選択肢をすべて選ぶ）\n" + rv.item_text(it) +
            '\n\nJSON だけで：{"selected":[番号...],"support":"full|partial|none","reason":"短く"}'
            "（support = 正しい選択肢を選ぶのに必要な内容が回答文にどれだけ書かれていたか）")
    j = rv.parse_json(rv.llm(sys_, user, 800))
    try:
        sel = sorted(int(x) for x in j.get("selected") or [])
    except Exception:  # noqa: BLE001
        sel = None
    return {"selected": sel, "solved": sel == sorted(it["correct"]), "support": j.get("support"), "reason": j.get("reason")}


def main():
    done = set()
    if os.path.exists(OUT):
        for ln in open(OUT, encoding="utf-8"):
            r = json.loads(ln)
            done.add((r["kind"], r["key"], r["cond"]))
    f = open(OUT, "a", encoding="utf-8")

    def put(row):
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()

    for cond in ("with", "without"):
        # 1. 基本：研究ごとに 1 つの会話
        for pid, name in STUDIES.items():
            if ("basic", pid, cond) in done:
                continue
            hist, turns = [], []
            for q in BASIC:
                q = q.format(name=name)
                hist.append({"role": "user", "content": q})
                r, sec = query(hist, cond)
                ans = r.get("response", "")
                hist.append({"role": "assistant", "content": ans})
                turns.append({"q": q, "a": ans, "level": r.get("comprehension"), "sec": sec, "error": r.get("error")})
                print(f"[basic {cond} {pid}] {sec}s {q}", flush=True)
            put({"kind": "basic", "key": pid, "cond": cond, "turns": turns})
        # 2. 中間・詳細：問題ごとに 1 問ずつ（会話の最初の質問として）
        for iid, (qm, qd) in QS.items():
            for tier, q in (("mid", qm), ("detail", qd)):
                if (tier, iid, cond) in done:
                    continue
                r, sec = query([{"role": "user", "content": q}], cond)
                put({"kind": tier, "key": iid, "cond": cond, "q": q, "a": r.get("response", ""),
                     "level": r.get("comprehension"), "sec": sec, "error": r.get("error")})
                print(f"[{tier} {cond} {iid}] {sec}s", flush=True)
    f.close()
    summarize()


def summarize():
    rows = [json.loads(ln) for ln in open(OUT, encoding="utf-8")]
    basic = {(r["key"], r["cond"]): "\n\n".join(f"Q: {t['q']}\nA: {t['a']}" for t in r["turns"]) for r in rows if r["kind"] == "basic"}
    one = {(r["kind"], r["key"], r["cond"]): f"Q: {r['q']}\nA: {r['a']}" for r in rows if r["kind"] in ("mid", "detail")}
    res, lines = [], []
    tier_name = {"basic": "基本", "mid": "中間", "detail": "詳細", None: "解けない"}
    expect = {"低": "basic", "中": "mid", "高": "detail"}
    for iid, it in ITEMS.items():
        pid = it["sources"][0]
        for cond in ("with", "without"):
            texts = {"basic": basic.get((pid, cond), "")}
            texts["mid"] = texts["basic"] + "\n\n" + one.get(("mid", iid, cond), "")
            texts["detail"] = texts["mid"] + "\n\n" + one.get(("detail", iid, cond), "")
            js = {t: judge(it, texts[t]) for t in ("basic", "mid", "detail")}
            found = next((t for t in ("basic", "mid", "detail") if js[t]["solved"]), None)
            # 中間・詳細の質問だけ（基本の会話なし）でも解けるか（参考）
            js_only = {t: judge(it, one.get((t, iid, cond), "")) for t in ("mid", "detail")}
            res.append({"id": iid, "difficulty": it["difficulty"], "cond": cond, "found": found,
                        "judge": js, "judge_only": js_only})
            print(f"{iid} {it['difficulty']} {cond}: {tier_name[found]}", flush=True)
    with open(OUT.replace(".jsonl", "_judge.json"), "w", encoding="utf-8") as g:
        json.dump(res, g, ensure_ascii=False, indent=1)
    order = ["basic", "mid", "detail", None]
    lines.append(f"テスト問題 {DATA['version']} の「答えが得られた深さ」（{time.strftime('%Y-%m-%d %H:%M')}、サーバー {URL}）")
    lines.append("深さ：基本 = 研究ごとの基本 5 問の会話で解けた／中間 = ＋論点を普通の言葉で聞く 1 問で解けた／詳細 = ＋専門用語で具体的に聞く 1 問で解けた")
    lines.append("")
    lines.append("問題       難易度 | 推定あり  推定なし | 想定どおりか")
    for iid, it in ITEMS.items():
        f = {r["cond"]: r["found"] for r in res if r["id"] == iid}
        exp = expect[it["difficulty"]]
        ok = ["一致" if f[c] == exp else ("浅い" if f[c] and order.index(f[c]) < order.index(exp) else "深い")
              for c in ("with", "without")]
        lines.append(f"{iid}  {it['difficulty']}    | {tier_name[f['with']]:4s}  {tier_name[f['without']]:4s} | {ok[0]}／{ok[1]}")
    lines.append("")
    for lv in ("低", "中", "高"):
        for c in ("with", "without"):
            fs = [r["found"] for r in res if r["difficulty"] == lv and r["cond"] == c]
            lines.append(f"{lv}（{c}）: " + "、".join(f"{tier_name[t]} {fs.count(t)}" for t in order))
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize()
    else:
        main()
