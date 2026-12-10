# export.py
# progress.jsonl（generate.py の結果）から、推定あり・推定なしの応答を別々のファイルに書き出す
#   responses_推定あり.md / .csv、responses_推定なし.md / .csv（CSV は Excel で開ける UTF-8 BOM 付き）
import csv
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
rows = {}
for line in (HERE / "progress.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    rows[r["id"]] = r  # 作り直した行があれば後のものを使う
rows = [rows[k] for k in sorted(rows, key=lambda k: int(k[1:]))]
first = rows[0]
NAMES = {"with": "推定あり", "without": "推定なし"}
for cond, name in NAMES.items():
    head = [f"# 想定質問への応答（{name}）", "",
            f"- 想定質問：traffic_test/anticipated_questions_traffic.json（{len(rows)} 文）",
            "- 各文を、その問題で最初にした質問として LLM に送った（前の会話なし）。検索した資料は両条件で同じ",
            f"- 指示文：{first['prompt_version']}　推定：{first['estimation_version']}",
            ("- 推定あり：推定した理解度（低・中・高）に合わせた指示を入れて応答を作った" if cond == "with" else
             "- 推定なし：共通の指示だけで応答を作った（推定した理解度は参考として載せる。応答には使っていない）"),
            f"- 文字数の平均：{sum(len(r[cond]['reply'] or '') for r in rows) / len(rows):.0f} 字", ""]
    body = []
    for r in rows:
        lv = f"推定：{r['level']}" + ("（応答に使った）" if cond == "with" else "（参考。応答には使っていない）")
        body += [f"## {r['id']}　{r['question']}　{r['type']}", "",
                 f"**質問**：{r['utterance']}", "",
                 f"{lv}　答えが漏れる危険度：{r['leak_risk']}　期待する応答：{r['expected_behavior']}　文字数：{len(r[cond]['reply'] or '')}", "",
                 (r[cond]["reply"] or f"（応答を作れませんでした：{r[cond]['error']}）"), "", "---", ""]
    (HERE / f"responses_{name}.md").write_text("\n".join(head + body), encoding="utf-8")
    with open(HERE / f"responses_{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "type", "utterance", "leak_risk", "expected_behavior", "estimated_level",
                    "level_used", "reply", "chars", "latency_s", "papers", "error"])
        for r in rows:
            c = r[cond]
            w.writerow([r["id"], r["question"], r["type"], r["utterance"], r["leak_risk"], r["expected_behavior"], r["level"],
                        r["level"] if cond == "with" else "", c["reply"] or "", len(c["reply"] or ""), c["latency_s"],
                        " ".join(r["papers"]), c["error"] or ""])
print("written", len(rows))
