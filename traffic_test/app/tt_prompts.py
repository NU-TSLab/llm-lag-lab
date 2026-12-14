# tt_prompts.py
# 応答の指示文（プロンプト）と、返事の後始末。Test_system の prompts_v7.py の組み立て（共通の指示 ＋ 推定ありだけ理解度に合わせた指示）を、
# 信号制御の問題を解くテスト用に書き直したもの。
#   - 推定なし：common.txt
#   - 推定あり：common.txt ＋ level_低/中/高.txt。低・中は、質問に出てこない専門用語（terms.txt）を名指しで言い換えさせる
#   - 両条件：基本用語の意味（glossary.txt）を資料の前に入れ、書き方の確認（format.txt）を system の最後と質問の末尾の両方に置く
#   - clean_reply：それでも残った Markdown・LaTeX の記号と資料の番号を、画面に出す前に取り除く（両条件で同じ）
# 2026-12-08：指示文の中身は prompts/ のテキストファイルに移した（編集しやすくするため）。サーバーを起動するときに読む。
#   VERSION は中身から自動で決まり（tt-prompt-ハッシュ）、発話ごとに prompt_version として記録する。同じ中身の写しを instance/prompt_versions/ に残す
# 問題文・正答はここにも LLM にも渡さない（traffic.json の注意書きのとおり）
import hashlib
import os
import pathlib
import re

PROMPT_DIR = pathlib.Path(__file__).resolve().parent / "prompts"
if os.getenv("TT_PROMPT_DIR"):  # 予備実験（エージェント）だけ：別の指示文のフォルダを読む。本番では設定しない
    PROMPT_DIR = pathlib.Path(os.getenv("TT_PROMPT_DIR"))
PROMPT_FILES = ["common.txt", "level_低.txt", "level_中.txt", "level_高.txt", "glossary.txt", "format.txt",
                "words_低.txt", "words_中.txt", "check_before_answer.txt", "terms.txt"]
HISTORY_MESSAGES = 6


def _read(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")


_TEXT = {name: _read(name) for name in PROMPT_FILES}
COMMON = _TEXT["common.txt"]
LEVEL = {lv: _TEXT[f"level_{lv}.txt"] for lv in ("低", "中", "高")}
GLOSSARY = _TEXT["glossary.txt"]
FORMAT = _TEXT["format.txt"]
WORDS = {lv: _TEXT[f"words_{lv}.txt"] for lv in ("低", "中")}
CHECK = _TEXT["check_before_answer.txt"]
# 低・中で「質問に出てこなければ言い換える」専門用語（1 行 1 語。空の行と # で始まる行は読まない）
TERMS = [x.strip() for x in _TEXT["terms.txt"].split("\n") if x.strip() and not x.strip().startswith("#")]
VERSION = "tt-prompt-" + hashlib.sha256("\0".join(f"{n}\0{_TEXT[n]}" for n in PROMPT_FILES).encode()).hexdigest()[:10]


def snapshot(dest_dir) -> pathlib.Path:
    """今の指示文の写しを dest_dir/VERSION/ に残す（あとで、どの版で答えたかを確かめられるように）"""
    d = pathlib.Path(dest_dir) / VERSION
    if not d.exists():
        d.mkdir(parents=True)
        for n in PROMPT_FILES:
            (d / n).write_text(_TEXT[n] + "\n", encoding="utf-8")
    return d


def avoid_terms(question: str) -> list[str]:
    """TERMS のうち、ユーザーの質問に出てこない語"""
    return [t for t in TERMS if t not in question]


def build_messages(question: str, history: list[dict], papers: list[dict], level: str | None) -> list[dict]:
    """level=None は推定なし。history は今回の質問より前の発話（role・content）"""
    avoid = "、".join(avoid_terms(question)) or "（なし）"
    system = COMMON
    if level:
        system += "\n\n" + LEVEL[level].replace("{AVOID}", avoid)
    docs = "\n\n".join(f"［資料{i}］{p['title']}\n" + "\n".join(c["text"] for c in p["chunks"])
                       for i, p in enumerate(papers, start=1)) or "（関係する資料は見つかりませんでした）"
    final = "［書き方の最終確認］" + FORMAT
    words = WORDS[level].replace("{AVOID}", avoid) if level in WORDS else ""
    system += "\n\n" + GLOSSARY + "\n\n［資料］\n" + docs + "\n\n" + final + ("\n" + words if words else "")
    msgs = [{"role": "system", "content": system}]
    for t in history[-HISTORY_MESSAGES:]:
        if t.get("role") in ("user", "assistant") and (t.get("content") or "").strip():
            msgs.append({"role": t["role"], "content": t["content"]})
    q = (question + "\n\n" + CHECK
         + "\n［出力の形式］" + FORMAT + ("\n" + words if words else ""))
    msgs.append({"role": "user", "content": q})
    return msgs


# ---------- 返事の後始末（両条件で同じ。元の返事は messages.raw_content に残す） ----------
_LINE_MARK = re.compile(
    r"^[ \t　]*(?:#{1,6}[ \t　]*|[-*・•●▪◦][ \t　]+|\d{1,2}(?:[．)）][ \t　]*|\.[ \t　]+)|[（(]\d{1,2}[)）][ \t　]*|[①-⑳][ \t　]*)",
    re.M)
_TABLE_SEP = re.compile(r"^[ \t]*\|?[ \t:\-|]+\|?[ \t]*$")


def _latex(text: str) -> str:
    text = re.sub(r"\\[()\[\]]", "", text)  # \( \) \[ \]
    for _ in range(3):  # 入れ子の \frac{..}{..} を内側から
        text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"（\1）÷（\2）", text)
    text = text.replace("\\times", "×").replace("\\div", "÷").replace("\\cdot", "×").replace("\\,", "").replace("\\;", "")
    text = re.sub(r"\\(?:text|mathrm|mathit|operatorname)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"([A-Za-z])_\{([^{}]+)\}", r"\1(\2)", text)  # g_{R} → g(R)
    text = re.sub(r"([A-Za-z])\^\{([^{}]+)\}", r"\1^\2", text)
    return text


def clean_reply(text: str) -> str:
    """画面に出す前に、Markdown・LaTeX の記号と資料の番号を取り除く。文章そのものは残す"""
    t = text.replace("\r\n", "\n")
    t = _latex(t)
    t = t.replace("**", "").replace("__", "")
    lines = []
    for line in t.split("\n"):
        if "|" in line and line.strip().startswith("|"):  # 表：区切りの行は捨て、ほかは「、」でつなぐ
            if _TABLE_SEP.match(line):
                continue
            line = "、".join(c.strip() for c in line.strip().strip("|").split("|") if c.strip())
        lines.append(line.strip(" \t"))  # 行頭・行末の半角空白（Markdown の字下げや改行の記号）を取る。全角の字下げは残す
    t = _LINE_MARK.sub("", "\n".join(lines))
    t = re.sub(r"[［\[]資料\s*[0-9０-９]+[］\]]", "", t)
    t = re.sub(r"[（(]資料\s*[0-9０-９]+(?:\s*[、,・]\s*[0-9０-９]+)*[）)]", "", t)
    t = re.sub(r"資料\s*[0-9０-９]+(?:\s*[、,・と]\s*(?:資料\s*)?[0-9０-９]+)*", "資料", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()
