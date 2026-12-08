# 07_dialogue_log_pdf.py
# 実験サイトの記録（app/instance/traffic_test.sqlite）から、一人分の対話ログをまとめた PDF を作る。
# 記録は読み取り専用で開く（書き換えない）。PDF は PyMuPDF の Story（HTML → PDF）で作る。
# 実行（traffic_test で）：../rakuten-env/bin/python scripts/07_dialogue_log_pdf.py 泉谷 [--notes reports/泉谷_notes.txt]
import argparse
import datetime as dt
import html
import io
import json
import pathlib
import re
import sqlite3
import sys

sys.dont_write_bytecode = True
import fitz  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from docs_config import DOCS  # noqa: E402

DB = pathlib.Path(__import__("os").getenv("TT_DB", ROOT / "app/instance/traffic_test.sqlite"))  # 試しの DB を読むときは TT_DB
FONT_DIR = "/usr/share/fonts/truetype"
FONT_FILE = "fonts-japanese-gothic.ttf"
TITLES = {d["pdf_name"]: d["title"] for d in DOCS}
EXCLUDED = {"asked": "意味を尋ねている語", "seen_user": "前に自分で使った語", "seen_assistant": "前の返事に出た語",
            "seen_question": "問題文に出た語"}
COND = {"with": "推定あり（理解度に合わせた指示を使う）", "without": "推定なし（共通の指示だけ）"}


def e(text):
    return html.escape(str(text if text is not None else ""))


def br(text):
    return e(text).replace("\n", "<br/>")


def t(ts):
    return dt.datetime.fromisoformat(ts) if ts else None


def hms(ts):
    return ts[11:19] if ts else "—"


def mmss(sec):
    sec = int(round(sec or 0))
    return f"{sec // 60}分{sec % 60:02d}秒"


def excluded_label(code):
    return "・".join(EXCLUDED.get(c, c) for c in (code or "").split("+") if c)


def load(pid):
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    p = conn.execute("SELECT * FROM participants WHERE pid = ?", (pid,)).fetchone()
    if not p:
        raise SystemExit(f"被験者 ID「{pid}」の記録がありません")
    q = lambda sql: [dict(r) for r in conn.execute(sql, (p["id"],))]  # noqa: E731
    return (dict(p),
            q("SELECT * FROM messages WHERE participant_id = ? ORDER BY id"),
            q("SELECT * FROM answers WHERE participant_id = ? ORDER BY id"),
            q("SELECT * FROM events WHERE participant_id = ? ORDER BY id"),
            {r["item_id"]: r["value"] for r in q("SELECT item_id, value FROM survey WHERE participant_id = ?")},
            q("SELECT * FROM presentations WHERE participant_id = ? ORDER BY seq")
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'presentations'").fetchone() else [])


def as_items(pres, msgs, events):
    """5 問連続正解の形式（2026-12-08〜）：出題 1 回を 1 問として並べる（同じ問題の再出題は別の行。選択肢・正答の番号は画面に出した並び）"""
    qdoc = json.load(open(ROOT / "traffic.json", encoding="utf-8"))
    base = {q["id"]: q for q in qdoc["questions"]}
    key0 = json.load(open(ROOT / "traffic_answer_key.json", encoding="utf-8"))["answers"]
    questions, key, label = [], {}, {}
    for r in pres:
        lab = f"{r['seq']}問目 {r['question_id']}" + (f"（{r['presentation_index']}回目）" if r["is_repeat"] else "") + \
              ("" if r["phase"] == "streak" else "・事後")
        label[r["id"]] = lab
        q = dict(base[r["question_id"]], id=lab, dialogue_enabled=bool(r["dialogue_enabled"]))
        if r["option_order"]:
            q["options"] = [base[r["question_id"]]["options"][i] for i in json.loads(r["option_order"])]
        questions.append(q)
        key[lab] = dict(key0.get(r["question_id"], {}), **({"correct": r["correct_display"]} if r["correct_display"] else {}))
    answers = [{"question_id": label[r["id"]], "answer": r["answer"], "elapsed_sec": r["elapsed_sec"]} for r in pres if r["answered_at"]]
    for m in msgs:
        if m.get("presentation_id") in label:
            m["question_id"] = label[m["presentation_id"]]
    for ev in events:  # 送れなかった質問は、そのとき出ていた出題に付ける
        if ev["type"] == "chat_rejected":
            r = next((r for r in pres if r["shown_at"] <= ev["created_at"] and (not r["answered_at"] or ev["created_at"] <= r["answered_at"])), None)
            if r:
                ev["question_id"] = label[r["id"]]
    return qdoc, key, questions, answers


def build_html(pid, notes):
    p, msgs, answers, events, survey, pres = load(pid)
    if pres:
        qdoc, key, questions, answers = as_items(pres, msgs, events)
    else:  # 10 問の形式（2026-12-07 まで）は、そのときの問題（v2）で出す
        qdoc = json.load(open(ROOT / "traffic_v2.json", encoding="utf-8"))
        key = json.load(open(ROOT / "traffic_answer_key_v2.json", encoding="utf-8"))["answers"]
        questions = qdoc["questions"]
    sdoc = json.load(open(ROOT / "app/data/survey.json", encoding="utf-8"))
    ans_by_q = {a["question_id"]: a for a in answers}
    users = [m for m in msgs if m["role"] == "user"]
    replies = [m for m in msgs if m["role"] == "assistant"]
    rejected = [ev for ev in events if ev["type"] == "chat_rejected"]

    # 選択式の正誤
    def judge(q):
        a, k = ans_by_q.get(q["id"]), key.get(q["id"], {})
        if q["type"] != "choice" or not a:
            return None
        return str(k.get("correct")) == str(a["answer"])

    choice_qs = [q for q in questions if q["type"] == "choice"]
    n_correct = sum(1 for q in choice_qs if judge(q))
    levels = [m["level"] for m in users if m["level"]]
    lat = [m["latency_ms"] / 1000 for m in replies if m["latency_ms"]]
    start, end = t(p["created_at"]), t(p["survey_done_at"] or p["test_end_at"])
    test_start = t(p["demo_done_at"])
    test_min = (t(p["test_end_at"]) - test_start).total_seconds() if p["test_end_at"] and test_start else None

    h = []
    h.append(f"<h1>対話ログ：被験者「{e(pid)}」</h1>")
    h.append(f"<p class='sub'>信号制御テスト（traffic_test）・問題 {e(qdoc.get('version'))}・"
             f"作成 {dt.datetime.now():%Y-%m-%d %H:%M}・記録の読み出し元 app/instance/traffic_test.sqlite</p>")

    # 1. 概要
    h.append("<h2>1. 概要</h2><div class='kv'>")
    rows = [
        ("条件", COND.get(p["condition"], p["condition"])),
        ("実施日時", f"{p['created_at'][:10]} {hms(p['created_at'])} 〜 {hms(p['survey_done_at'] or p['test_end_at'])}"
                     + (f"（全体 {mmss((end - start).total_seconds())}）" if start and end else "")),
        ("本番の時間", mmss(test_min) if test_min is not None else "—"),
        ("進み具合", "最後まで完了（アンケート回答済み）" if p["stage"] == "end" else p["stage"]),
        ("正答数", f"{n_correct} / {len(choice_qs)} 問"),
        ("質問の数", f"{len(users)} 件（送れなかった質問 {len(rejected)} 件）"),
        ("推定理解度", "・".join(f"{lv} {levels.count(lv)} 件" for lv in ("低", "中", "高")) +
                         ("（応答に使用）" if p["condition"] == "with" else "（記録のみ。応答には使わない）")),
        ("返事の時間", f"平均 {sum(lat) / len(lat):.1f} 秒・最長 {max(lat):.1f} 秒" if lat else "—"),
        ("端末", p.get("user_agent") or "—"),
    ]
    h += [f"<p class='kv'><b>{e(a)}</b>：{e(b)}</p>" for a, b in rows]
    h.append("</div>")

    # 2. 問題ごとの結果
    h.append("<h2>2. 問題ごとの結果</h2><table class='grid'><tr><th>問題</th><th>対話</th><th>回答</th>"
             "<th>正答</th><th>正誤</th><th>解答時間</th><th>質問数</th><th>推定（質問ごと）</th></tr>")
    for q in questions:
        a = ans_by_q.get(q["id"])
        qlv = [m["level"] for m in users if m["question_id"] == q["id"]]
        j = judge(q)
        ok = "—" if j is None else ("○" if j else "×")
        ans = (a["answer"] if q["type"] == "choice" else "記述（下に全文）") if a else "未回答"
        h.append(f"<tr><td>{q['id']}</td><td>{'あり' if q['dialogue_enabled'] else 'なし'}</td><td>{e(ans)}</td>"
                 f"<td>{e(key.get(q['id'], {}).get('correct') or '—')}</td><td>{ok}</td>"
                 f"<td>{mmss(a['elapsed_sec']) if a else '—'}</td><td>{len([m for m in users if m['question_id'] == q['id']])}</td>"
                 f"<td>{e('・'.join(qlv) or '—')}</td></tr>")
    h.append("</table>")

    # 3. 対話ログ
    h.append("<h2>3. 対話ログ（問題ごと）</h2>"
             "<p class='note'>返事は記録された文字列をそのまま載せています（「**」などの記号も、参加者の画面にそのまま表示されたものです）。"
             "推定の「文章」は文章難易度、「語彙」は専門語彙難易度です。除いた語は語彙の計算に入れていません。</p>")
    for q in questions:
        a = ans_by_q.get(q["id"])
        h.append(f"<h3>{q['id']}（{'選択式' if q['type'] == 'choice' else '記述式'}・対話システム{'あり' if q['dialogue_enabled'] else 'なし'}）</h3>")
        h.append(f"<div class='qbox'>{br(q['text'])}")
        if q.get("options"):
            h.append("<br/>" + "<br/>".join(f"{i}. {e(o)}" for i, o in enumerate(q["options"], 1)))
        h.append("</div>")
        turns = [m for m in msgs if m["question_id"] == q["id"]]
        rej = [ev for ev in rejected if ev["question_id"] == q["id"]]
        if not turns and q["dialogue_enabled"]:
            h.append("<p class='none'>この問題では質問していません。</p>")
        for m in turns:
            if m["role"] == "user":
                est = json.loads(m["estimation"] or "null") or {}
                s, v = est.get("sentence", {}), est.get("vocab", {})
                terms = []
                for tm in v.get("terms", []):
                    x = f"{tm['term']}（{tm.get('value')}"
                    x += f"・除外：{excluded_label(tm['excluded'])}）" if tm.get("excluded") else "）"
                    terms.append(x)
                mask = (s.get("mask") or {})
                h.append(f"<div class='user'><div class='who'>参加者　{hms(m['created_at'])}　#{m['id']}</div>{br(m['content'])}"
                         f"<div class='est'>推定：<b>{e(m['level'])}</b>"
                         f"{'（応答に使用）' if m['used_level'] else ''}　文章 {e(s.get('score'))}"
                         f"{'（置き換え前 ' + str(mask.get('score_without_mask')) + '）' if mask.get('replaced') else ''}"
                         f"・語彙 {e(v.get('score'))}<br/>専門語：{e('、'.join(terms) or 'なし')}"
                         + (f"<br/>文章難易度に使った文：{e(mask.get('masked_input'))}" if mask.get("replaced") else "")
                         + "</div></div>")
            else:
                ret = json.loads(m["retrieval"] or "null") if m.get("retrieval") else None
                if ret is None:  # 検索結果は質問の行に入っている
                    prev = next((u for u in reversed(users) if u["id"] < m["id"]), None)
                    ret = json.loads(prev["retrieval"] or "null") if prev and prev.get("retrieval") else None
                refs = "、".join(TITLES.get(x["pdf_name"], x["pdf_name"]) for x in (ret or {}).get("papers", []))
                err = f"<div class='err'>エラー：{e(m['error'])}</div>" if m.get("error") else ""
                h.append(f"<div class='bot'><div class='who'>対話システム　返事まで {m['latency_ms'] / 1000:.1f} 秒　#{m['id']}</div>"
                         f"{br(m['content']) or '（空の返事）'}{err}"
                         f"<div class='ref'>検索した資料：{e(refs or 'なし')}</div></div>")
        for ev in rej:
            h.append(f"<div class='rej'>送れなかった質問（{hms(ev['created_at'])}）：理由 {e(ev['detail'])}</div>")
        if a:
            k = key.get(q["id"], {})
            if q["type"] == "choice":
                j = judge(q)
                h.append(f"<div class='ans'>回答：{e(a['answer'])}. {e(q['options'][int(a['answer']) - 1])}　"
                         f"（正答 {k.get('correct')}・{'正解' if j else '不正解'}・解答時間 {mmss(a['elapsed_sec'])}）</div>")
            else:
                h.append(f"<div class='ans'>回答（解答時間 {mmss(a['elapsed_sec'])}）：<br/>{br(a['answer'])}</div>")
                if k.get("model_answer"):
                    h.append(f"<div class='model'>模範解答：{br(k['model_answer'])}<br/>採点の観点：<br/>"
                             + "<br/>".join(f"・{e(r['criterion'])}" for r in k.get("rubric", [])) + "</div>")

    # 4. 操作ログ（説明・デモ・画面の切り替えなど）
    h.append("<h2>4. 操作ログ（主なもの）</h2><table class='grid'><tr><th>時刻</th><th>問題</th><th>操作</th><th>内容</th></tr>")
    names = {"start": "開始", "advance": "画面を進めた", "demo_chat": "デモで送った質問", "hidden": "ほかの画面に切り替えた",
             "visible": "画面に戻った", "paste": "貼り付け", "confirm_cancel": "「次へ」の確認で取り消した",
             "chat_rejected": "送れなかった質問", "no_dialogue_notice": "対話なしの案内を表示"}
    for ev in events:
        if ev["type"] in ("demo_step", "question_shown"):
            continue
        h.append(f"<tr><td>{hms(ev['created_at'])}</td><td>{e(ev['question_id'] or '—')}</td>"
                 f"<td>{e(names.get(ev['type'], ev['type']))}</td><td>{e(ev['detail'])}</td></tr>")
    h.append("</table>")

    # 5. アンケート
    labels = sdoc["scale"]["labels"]
    h.append("<h2>5. アンケート</h2><p class='note'>1＝まったく そう思わない 〜 5＝とても そう思う。"
             "種類と逆転は分析用の区別で、参加者には見せていません。</p>"
             "<table class='grid'><tr><th>項目</th><th>内容</th><th>種類</th><th>回答</th></tr>")
    for it in sdoc["items"]:
        val = survey.get(it["id"], "—")
        role = {"target": "対象", "dummy": "ダミー"}.get(it["role"], it["role"]) + ("・逆転" if it.get("reverse") else "")
        lab = labels[int(val) - 1] if str(val).isdigit() else ""
        h.append(f"<tr><td>{it['id']}</td><td>{e(it['text'])}</td><td>{e(role)}</td><td>{e(val)}（{e(lab)}）</td></tr>")
    for it in sdoc.get("choices", []):
        h.append(f"<tr><td>{it['id']}</td><td>{e(it['text'])}</td><td>背景</td><td>{e(survey.get(it['id'], '—'))}</td></tr>")
    free = sdoc.get("free")
    free_items = free if isinstance(free, list) else ([free] if free else [])
    for it in free_items:
        h.append(f"<tr><td>{e(it.get('id'))}</td><td>{e(it.get('text'))}</td><td>自由記述</td>"
                 f"<td>{br(survey.get(it.get('id')) or '（記入なし）')}</td></tr>")
    h.append("</table>")

    # 6. 気づいた点（記録から機械的に数えたもの ＋ 実験者のメモ）
    md = [m for m in replies if "**" in m["content"] or re.search(r"(?m)^\s*(?:[-*]|\d+\.)\s", m["content"])]
    src = [m for m in replies if re.search(r"資料\s*[0-9０-９]", m["content"])]
    slow = [m for m in replies if (m["latency_ms"] or 0) >= 30000]
    empty = [m for m in replies if not m["content"].strip() or m.get("error")]
    h.append("<h2>6. 気づいた点</h2><p class='note'>（1）〜（4）は記録から自動で数えたものです。</p>")
    h.append(f"<p class='item'>（1）Markdown の記号（**、行頭の - や番号）を含む返事：{len(md)} / {len(replies)} 件"
             + (f"（#{'、#'.join(str(m['id']) for m in md)}）" if md else "") + "。指示文では使わないよう指示しています。</p>")
    h.append(f"<p class='item'>（2）資料の番号（「資料1」など）を書いた返事：{len(src)} 件"
             + (f"（#{'、#'.join(str(m['id']) for m in src)}）" if src else "") + "。指示文では書かないよう指示しています。</p>")
    h.append(f"<p class='item'>（3）返事まで 30 秒以上かかったもの：{len(slow)} 件"
             + (f"（{'、'.join(f'#{m['id']} {m['latency_ms'] / 1000:.1f} 秒' for m in slow)}）" if slow else "") + "。</p>")
    h.append(f"<p class='item'>（4）空の返事・エラー：{len(empty)} 件。送れなかった質問：{len(rejected)} 件。</p>")
    for n in notes:
        h.append(f"<p class='item'>{e(n)}</p>")
    return "\n".join(h)


CSS = f"""
@font-face {{ font-family: jp; src: url({FONT_FILE}); }}
* {{ font-family: jp; }}
body {{ font-size: 9pt; line-height: 1.5; }}
h1 {{ font-size: 16pt; margin: 0 0 2pt 0; }}
h2 {{ font-size: 12pt; margin: 14pt 0 4pt 0; border-bottom: 1px solid #555; }}
h3 {{ font-size: 10.5pt; margin: 10pt 0 3pt 0; color: #1f3a68; }}
p.sub {{ font-size: 8pt; color: #555; margin: 0 0 6pt 0; }}
p.note {{ font-size: 8pt; color: #444; }}
p.none {{ color: #666; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #999; padding: 2pt 4pt; vertical-align: top; text-align: left; }}
th {{ background-color: #eceff4; }}
div.kv {{ border: 1px solid #999; padding: 4pt 6pt; background-color: #f7f8fb; }}
p.kv {{ margin: 0 0 2pt 0; }}
div.qbox {{ background-color: #f4f4f4; border: 1px solid #ccc; padding: 4pt; margin: 2pt 0 4pt 0; }}
div.user {{ background-color: #e8f1fb; border-left: 3px solid #3d7bd9; padding: 4pt; margin: 4pt 0 2pt 0; }}
div.bot {{ background-color: #fbfbf6; border-left: 3px solid #9a9a6a; padding: 4pt; margin: 2pt 0 4pt 0; }}
div.who {{ font-size: 7.5pt; color: #555; }}
div.est {{ font-size: 7.5pt; color: #2c4f80; margin-top: 2pt; }}
div.ref {{ font-size: 7.5pt; color: #666; margin-top: 2pt; }}
div.err, div.rej {{ color: #a00; }}
div.ans {{ background-color: #eef7ee; border: 1px solid #7a7; padding: 4pt; margin: 4pt 0; }}
div.model {{ font-size: 8pt; color: #333; border: 1px dashed #aaa; padding: 4pt; margin: 2pt 0 6pt 0; }}
p.item {{ margin: 0 0 4pt 0; background-color: #ffffff; }}  /* 白の背景は、段落の途中で改ページしないための目印 */
div.qbox, div.user, div.bot, div.ans, div.model, tr {{ page-break-inside: avoid; }}
"""


def _cut(lines, boxes, top, limit):
    """top〜limit のあいだで、文字の行や色つきの枠を切らない一番下の位置を返す"""
    def free(y, spans):
        return all(not (s[0] + 0.5 < y < s[1] - 0.5) for s in spans)
    for spans in (lines + boxes, lines):  # まず枠も切らない位置、なければ行だけ切らない位置
        y = limit
        while y > top + 60:
            if free(y, spans):
                # 見出しだけがページの最後に残るなら、見出しの前で切る
                above = [ln for ln in lines if ln[1] <= y + 0.5]
                last = max(above, key=lambda ln: ln[1], default=None)
                if last and last[2] >= 10.4 and free(last[0] - 1, spans) and last[0] - 1 > top + 60:
                    return last[0] - 1
                return y
            y -= 0.5
    return limit


def write_pdf(body, out, pid):
    # 全体を縦長の 1 ページに描いてから、行や枠の切れ目で A4 に切り分ける
    # （Story の改ページは、前のページの枠の背景を次のページの上端にも描いてしまうため使わない）
    page = fitz.paper_rect("a4")
    mx, top_m, bottom_m = 42, 42, 50
    width, usable = page.width - 2 * mx, page.height - top_m - bottom_m
    story = fitz.Story(html=f"<html><body>{body}</body></html>", user_css=CSS, archive=fitz.Archive(FONT_DIR))
    tall_rect = fitz.Rect(0, 0, width, 50000)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    dev = writer.begin_page(tall_rect)
    more, filled = story.place(tall_rect)
    if more:
        raise SystemExit("内容が長すぎます（縦長のページに入りきりません）")
    story.draw(dev)
    writer.end_page()
    writer.close()
    tall = fitz.open("pdf", buf.getvalue())
    tp = tall[0]
    lines = [(ln["bbox"][1], ln["bbox"][3], max((sp["size"] for sp in ln["spans"]), default=0))
             for b in tp.get_text("dict")["blocks"] for ln in b.get("lines", [])]
    boxes = [(d["rect"].y0, d["rect"].y1) for d in tp.get_drawings() if d.get("fill") and d["rect"].height > 2]
    total = max([fitz.Rect(filled).y1] + [s[1] for s in lines + boxes]) + 2
    cuts, y = [0.0], 0.0
    while total - y > usable:
        y = _cut(lines, boxes, y, y + usable)
        cuts.append(y)
    cuts.append(total)

    doc = fitz.open()
    font = f"{FONT_DIR}/{FONT_FILE}"
    n = len(cuts) - 1
    for i in range(n):
        a, b = cuts[i], cuts[i + 1]
        pg = doc.new_page(width=page.width, height=page.height)
        pg.show_pdf_page(fitz.Rect(mx, top_m, mx + width, top_m + (b - a)), tall, 0, clip=fitz.Rect(0, a, width, b))
        pg.insert_text((mx, page.height - 26), f"対話ログ：{pid}　{i + 1} / {n}",
                       fontsize=7.5, fontname="jp", fontfile=font, color=(0.4, 0.4, 0.4))
    doc.subset_fonts()  # 日本語フォントは使った字だけを埋め込む
    doc.save(str(out), garbage=4, deflate=True)
    doc.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pid")
    ap.add_argument("--notes", help="「気づいた点」に足すメモ（1 行 1 項目）")
    ap.add_argument("--out")
    a = ap.parse_args()
    notes = [x.strip() for x in open(a.notes, encoding="utf-8")] if a.notes else []
    out = pathlib.Path(a.out) if a.out else ROOT / "reports" / f"dialogue_log_{a.pid}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_pdf(build_html(a.pid, [n for n in notes if n]), out, a.pid)
    print(out, fitz.open(str(out)).page_count, "ページ")


if __name__ == "__main__":
    main()
