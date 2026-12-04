# ▶️ build_items_v7.py：items_src_v7.py → test_items_traffic_v7.json と item_list_v7.md（2026-12-02）
# - 形式の確認：items.load_test_items（アプリの起動時と同じ確認）と、問題数（テスト1：低3・中2、テスト2：低8・中5・高2）
# - これまでの問題との重なりの確認：過去の版（items/・items_v4/・items_v5*/）の全問題と、問題文・正答の文字 3-gram の重なり（Jaccard）を計算し、
#   最も近い過去の問題を item_list_v7.md に書く。OVERLAP_LIMIT を超えたら止める
# - 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/3_test_items/build_items_v7.py
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(os.path.dirname(HERE))  # …/Test_system（items.py と過去の問題がある）
sys.path.insert(0, TS)
sys.path.insert(0, HERE)

import items  # noqa: E402
import items_src_v7 as src  # noqa: E402

VERSION = "traffic-v7.4"
OUT_JSON = os.path.join(HERE, "test_items_traffic_v7.json")
OUT_MD = os.path.join(HERE, "item_list_v7.md")
EXPECTED = {"test1": {"低": 3, "中": 2, "高": 0}, "test2": {"低": 8, "中": 5, "高": 2}}
OVERLAP_LIMIT = 0.35  # 問題文＋正答の 3-gram Jaccard。これを超える過去の問題があれば作り直す


def grams(text: str, n: int = 3) -> set:
    t = "".join(ch for ch in text if not ch.isspace() and ch not in "、。（）()「」・：:")
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def item_text(it: dict) -> str:
    return it["question"] + " ".join(it["options"][i] for i in it.get("correct") or [])


def past_items() -> list[dict]:
    files = sorted(glob.glob(os.path.join(TS, "items", "test_items*.json")) + glob.glob(os.path.join(TS, "items_v4", "*.json"))
                   + glob.glob(os.path.join(TS, "items_v4", "review", "traffic-*.json"))
                   + glob.glob(os.path.join(TS, "items_v5*", "test_items*.json")))
    out, seen = [], set()

    def walk(o, f):
        if isinstance(o, dict):
            if "question" in o and "options" in o:
                if o["question"] not in seen and "【サンプル】" not in o["question"]:
                    seen.add(o["question"])
                    out.append({**o, "_file": os.path.relpath(f, TS)})
            for v in o.values():
                walk(v, f)
        elif isinstance(o, list):
            for v in o:
                walk(v, f)

    for f in files:
        with open(f, encoding="utf-8") as fh:
            walk(json.load(fh), f)
    return out


def main():
    data = {
        "version": VERSION,
        "is_sample": False,
        "description": ("traffic-v7。テスト1（練習・デモンストレーション）= 5問（低3・中2）、テスト2 = 15問（低8・中5・高2）。全員に同じ問題を出し、"
                        "出題順だけ参加者ごとにランダム（token で決まる）。テスト1は、2回目の質問でどんなこと（研究の目的・方法・結果・今後の課題）を"
                        "聞けばよいかを知ってもらうためのもの。これまでの版（traffic27・traffic-v4・traffic-v5）と同じ事実・同じ問いは使っていない。"
                        "低 = 専門用語を使わない、中 = 専門用語に易しい説明を付ける、高 = 専門用語を説明なしで使う。"
                        "category・sources・explanation は集計・確認用で参加者には表示されない"),
        "design": {"categories": ["背景・目的", "方法", "結果", "考察"], "levels": ["低", "中", "高"],
                   "counts": EXPECTED, "test1_role": "練習（デモンストレーション）"},
        "revisions": [{"version": "traffic-v7.0", "date": "2026-12-02", "note": "初版"},
                      {"version": "traffic-v7.1", "date": "2026-12-02", "note": "会話から答えを得られなかった 6 問を差し替え（T1-02・T1-04・T2-07・T2-08・T2-13・T2-15）"},
                      {"version": "traffic-v7.2", "date": "2026-12-04", "note": "問題文・選択肢の（ ）をなくした（内容・正答は変えていない。T1-02・T1-04・T1-05・T2-01・T2-02・T2-08〜T2-14）"},
                      {"version": "traffic-v7.3", "date": "2026-12-04", "note": "全 20 問の問題文・選択肢を簡潔にした（内容・正答・難易度は変えていない）"},
                      {"version": VERSION, "date": "2026-12-04", "note": "低に固定した応答の基本の会話で答えられなかった低の 8 問を作り直し（T1-01・T2-01・T2-02・T2-03・T2-05・T2-06・T2-07・T2-08）"}],
        "tests": {"test1": src.TEST1, "test2": src.TEST2},
    }
    for name, its in data["tests"].items():
        counts = {d: sum(it["difficulty"] == d for it in its) for d in items.DIFFICULTIES}
        assert counts == EXPECTED[name], (name, counts)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    items.load_test_items(OUT_JSON)  # アプリと同じ形式の確認

    past = past_items()
    past_g = [(p, grams(item_text(p))) for p in past]
    lines = [f"# テスト問題 {VERSION}（一覧）", "", data["description"], "",
             f"- ◎ = 正答。「最も近い過去の問題」は、過去の版の {len(past)} 問との、問題文＋正答の文字 3-gram の重なり（Jaccard、0〜1）", ""]
    worst = 0.0
    for name, title in (("test1", "テスト1（練習・5問）"), ("test2", "テスト2（15問）")):
        lines += [f"## {title}", ""]
        for it in data["tests"][name]:
            g = grams(item_text(it))
            sim, near = max(((len(g & pg) / len(g | pg), p) for p, pg in past_g), key=lambda x: x[0])
            worst = max(worst, sim)
            lines += [f"### {it['id']}　{it['category']} × {it['difficulty']}", "", it["question"], ""]
            lines += [f"{'ABCD'[i]}. {'◎ ' if i in it['correct'] else ''}{o}" for i, o in enumerate(it["options"])]
            lines += ["", f"- 根拠（{', '.join(it['sources'])}）：{it['explanation']}",
                      f"- 最も近い過去の問題（{sim:.2f}、{near['_file']} {near.get('id')}）：{near['question'][:80]}", ""]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"✅ {OUT_JSON}（{VERSION}）／ {OUT_MD}")
    print(f"過去の問題 {len(past)} 問との重なりの最大値：{worst:.2f}（上限 {OVERLAP_LIMIT}）")
    assert worst <= OVERLAP_LIMIT, "過去の問題と重なりの大きい問題があります（item_list_v7.md を確認）"


if __name__ == "__main__":
    main()
