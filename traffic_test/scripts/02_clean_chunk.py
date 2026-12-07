# 02_clean_chunk.py
# work/raw/<名前>.txt（01_extract_raw.py の出力）を整形して Markdown にし、チャンクに分ける。
#   出力: work/clean/<名前>.md      … 整形した本文（見出しは ## / ### / ####）
#         work/chunks/<名前>.jsonl  … 1 行 1 チャンク {"pdf_name", "chunk_index", "heading", "content"}
#         work/chunks/summary.csv   … 論文ごとのチャンク数・文字数
# 整形は規則だけで行い（LLM は使わない）、本文の言い回しは変えない。行うのは次のことだけ：
#   - 柱・ノンブル・掲載誌名など本文でない行、表のセル・図中の文字・崩れた数式の断片を捨てる
#   - PDF の折り返しでできた改行をつなぐ（段落の区切りは残す）
#   - 章・節の番号つきの行を Markdown の見出しにする
#   - 参考文献・謝辞から後ろを捨てる
#   - docs_config.py に書いた OCR の明らかな読み違いだけ置き換える
# チャンクは既存の ragdb と同じく「見出しごと」。長い節は文の切れ目で約 MAX_CHARS 字以内に分け、各チャンクの先頭に節の見出しを付ける。
# 実行: ../rakuten-env/bin/python scripts/02_clean_chunk.py   （traffic_test で）
import csv
import json
import pathlib
import re
import statistics
import sys
import unicodedata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from docs_config import COMMON_STOP, DOCS  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW, CLEAN, CHUNKS = ROOT / "work" / "raw", ROOT / "work" / "clean", ROOT / "work" / "chunks"

MAX_CHARS = 600   # 1 チャンクの本文の上限の目安（既存 ragdb は平均 250〜400 字・最大 1000 字程度）
MIN_CHARS = 120   # これより短い断片は前（または次）のチャンクとまとめる

# ---------- 行の判定 ----------
FW = str.maketrans("０１２３４５６７８９．", "0123456789.")
HEADING_PATTERNS = [
    # (正規表現, 見出しの深さ)  … 数字は全角も可（判定は半角に直してから）
    (re.compile(r"^第\s*\d+\s*章\s*[^\s「『].*$"), 2),
    (re.compile(r"^\d+\.\d+\.\d+\.?\s+\S.{0,40}$"), 4),
    (re.compile(r"^\d+\.\d+\.?\s+\S.{0,40}$"), 3),
    (re.compile(r"^\d+\s*\.\s*\S.{0,30}$"), 2),         # 1. はじめに / １．はじめに
    (re.compile(r"^\(\d+\)\s*\S.{0,30}$"), 4),          # (1) 位置
    (re.compile(r"^[a-z]\)\s*\S.{0,30}$"), 4),          # a) 実験日時
    (re.compile(r"^[（(][a-z][）)]\s*\S.{0,30}$"), 4),   # (a) ...
]
CAPTION = re.compile(r"^(図|表|Figure|Fig\.|Table)\s*[-‐－]?\s*[0-9０-９]+([.．\-－][0-9０-９]+)?[.．]?\s*\S")
SENT_END = "。．.!?！？」）)"
JP = re.compile(r"[\u3041-\u30fa\u30fc-\u30ff\u3400-\u9fff]")  # かなと漢字（中黒「・」は含めない）


def norm_math(s: str) -> str:
    """数式用の英数字（𝑓 など U+1D400〜）だけ普通の英数字に直す。句読点などは変えない"""
    return "".join(unicodedata.normalize("NFKC", c) if 0x1D400 <= ord(c) <= 0x1D7FF else c for c in s)


def heading_level(line: str) -> int:
    s = line.strip().translate(FW)
    if len(s) > 45 or s.endswith(("。", "．", "，", "、", "：")):
        return 0
    # 句読点のある長めの文は見出しではない（「4.8 の通りである．」など）
    if re.search(r"[，、。]", s) and len(s) > 12:
        return 0
    # 番号のすぐ後が助詞・単位 → 本文（「3．で算出した」「4.16 に示す．」）
    if re.match(r"^\d+(\.\d+)*\s*\.?\s*(の|と|で|を|が|に示|より|から|，|、|%|％|倍|秒|台|m|km|\[|［)", s):
        return 0
    # 表の値・式の番号（「1000 観測値 0.77」「0.37 ※」「・・・（１）」）
    if "・・・" in s or "※" in s or re.match(r"^0\.", s) or re.match(r"^\d{3,}", s):
        return 0
    body = re.sub(r"^(第\s*)?\d+(\.\d+)*\s*[.章]?", "", s)  # 先頭の節番号を除いた部分
    if len(re.findall(r"\d", body)) > len(JP.findall(body)):
        return 0
    for pat, lv in HEADING_PATTERNS:
        if pat.match(s):
            # 数字だけ・数値の並び（表の値）は見出しにしない
            if not JP.search(s) and not re.search(r"[A-Za-z]{3,}", s):
                return 0
            return lv
    return 0


def is_caption(s: str) -> bool:
    m = CAPTION.match(s)
    if not m or len(s) > 60:
        return False
    # 「図2.1 に示すように」「Table 1.は観測値」のような本文は図表の題ではない
    rest = s[m.end() - 1:].lstrip()
    return not re.match(r"^(は|に|を|の|が|で|と|や|より|から|，|、|では|には|～|~)", rest) and "．" not in s[:-1]


def is_noise(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    # 崩れた数式・記号だけの行
    letters = len(JP.findall(s)) + len(re.findall(r"[A-Za-z]", s))
    if letters == 0:
        return True
    if "⁄" in s or re.search(r"(.)\1\1", s) and not JP.search(s):
        return True
    # 日本語を含まず、演算子のある行は崩れた数式
    if not JP.search(s) and re.search(r"[=−∙∑√±×÷≦≧≤≥]|・・・", s):
        return True
    return False


def prose_like(s: str) -> bool:
    """本文らしい行か（折り返しのある文の一部）"""
    return len(s) >= 16 or s.endswith(tuple("。．，、"))


LIST_HEAD = re.compile(r"^(・|●|○|■|◆|-|－|[①-⑳]|\(\d+\)|（\d+）|[ⅰ-ⅻⅠ-Ⅻ]|\[)")


def keep_paragraph(p: str) -> bool:
    """段落として残すか。図の中の文字・出典の注記・式が抜けて意味をなさない文・本文中の参考文献リストを捨てる"""
    if re.fullmatch(r".{0,3}[（(]出典[:：].*[）)]", p):
        return False
    if re.fullmatch(r"ここで[，、]である[．。]", p):
        return False
    if re.search(r"pp\.\s*\d", p) and "：" in p:  # 参考文献の並び
        return False
    if not re.search(r"[。．.]", p) and not LIST_HEAD.match(p):  # 文になっていない断片（図の中の文字など）
        return False
    return True


# ---------- 1 論文の整形 ----------
def clean_doc(cfg: dict) -> str:
    raw = (RAW / (pathlib.Path(cfg["pdf_name"]).stem + ".txt")).read_text(encoding="utf-8")
    pages = re.split(r"<<<PAGE (\d+)>>>\n", raw)[1:]
    p0, p1 = cfg["pages"]
    lines = []
    for i in range(0, len(pages), 2):
        n = int(pages[i])
        if p0 <= n <= p1:
            # 制御文字・私用領域の文字（記号フォントの文字化け）を消してから使う
            page = [re.sub(r"[\x00-\x08\x0b-\x1f\x7f\ue000-\uf8ff]", "", norm_math(l)).rstrip()
                    for l in pages[i + 1].splitlines()]
            # 各ページ先頭の柱・ノンブル（空行を除いて数える）
            k = cfg.get("header_lines", 0)
            while k and page:
                if page.pop(0).strip():
                    k -= 1
            lines += page
            lines.append("<<<PAGEBREAK>>>")
    drop = [re.compile(p) for p in cfg.get("drop_lines", [])]
    for a, b in cfg.get("replace", []):
        lines = [l.replace(a, b) for l in lines]
    if cfg.get("dedupe_doubled_ascii"):
        # フォントの都合で英字が 2〜4 つずつ出る（CCRR → CR）。すべての文字が同じ数ずつ並んだ英字の連なりだけ直す
        def _dedupe(m):
            w = m.group(0)
            for k in (4, 3, 2):
                if len(w) % k == 0 and all(len(set(w[i:i + k])) == 1 for i in range(0, len(w), k)):
                    return w[::k]
            return w
        lines = [re.sub(r"[A-Za-z\u03b1-\u03c9]{2,}", _dedupe, l) for l in lines]
    lines = [re.sub(r"・・・\s*[（(][0-9０-９]+[）)]\s*", "", l) for l in lines]  # 式の番号「・・・（１）」

    # 表紙・英文概要などを飛ばす
    if cfg.get("skip_until"):
        pat = re.compile(cfg["skip_until"])
        for k, l in enumerate(lines):
            if pat.search(l):
                lines = lines[k:]
                break
        else:
            raise SystemExit(f"{cfg['pdf_name']}: skip_until が見つからない")
    if cfg.get("abstract"):
        lines.insert(0, "<<<H2 要旨>>>")  # 論文冒頭の要旨（概要）に見出しを付ける
    for start, end in cfg.get("drop_between", []):
        s_pat, e_pat = re.compile(start), re.compile(end)
        out, skipping = [], False
        for l in lines:
            if not skipping and s_pat.search(l):
                skipping = True
            elif skipping and e_pat.search(l):
                skipping = False
            if not skipping:
                out.append(l)
        lines = out

    # 参考文献・謝辞から後ろを捨てる
    stop = re.compile(cfg.get("stop_at", COMMON_STOP))
    for k, l in enumerate(lines):
        if stop.match(l.strip()):
            lines = lines[:k]
            break

    # 目次（点線のある行）
    lines = [l for l in lines if "....." not in l and "…………" not in l]
    # 柱・ノンブルなど
    lines = [l for l in lines if l == "<<<PAGEBREAK>>>" or not any(p.match(l.strip()) for p in drop)]
    lines = [l for l in lines if l != "<<<PAGEBREAK>>>"]

    # 「1.」の次の行が「はじめに」のように番号と見出しが分かれているものをつなぐ
    merged = []
    k = 0
    while k < len(lines):
        s = lines[k].strip()
        if re.fullmatch(r"[0-9０-９]+(\s*[.．][0-9０-９]+)*\s*[.．]?", s) and k + 1 < len(lines):
            nxt = lines[k + 1].strip()
            if nxt and len(nxt) <= 30 and not nxt.endswith(("。", "．")):
                merged.append(f"{s} {nxt}")
                k += 2
                continue
        merged.append(lines[k])
        k += 1
    lines = merged

    # 行の種類を決める
    typ = []
    for l in lines:
        s = l.strip()
        if not s:
            typ.append("blank")
        elif s.startswith("<<<H2 "):
            typ.append("heading")
        elif heading_level(s):
            typ.append("heading")
        elif is_caption(s):
            typ.append("caption")
        elif is_noise(s):
            typ.append("noise")
        else:
            typ.append("text")

    # 短い行が 3 行以上続く所は表のセル・図中の文字とみなして捨てる
    k = 0
    while k < len(lines):
        if typ[k] in ("text", "noise") and not prose_like(lines[k].strip()):
            j = k
            while j < len(lines) and (typ[j] in ("text", "noise", "blank") and not prose_like(lines[j].strip())):
                j += 1
            run = [t for t in typ[k:j] if t != "blank"]
            if len(run) >= 3:
                for m in range(k, j):
                    typ[m] = "noise"
            k = max(j, k + 1)
        else:
            k += 1

    # 本文の 1 行の長さ（段落の終わりを見分けるため）
    lens = [len(lines[k].strip()) for k in range(len(lines)) if typ[k] == "text" and len(lines[k].strip()) >= 10]
    full = statistics.quantiles(lens, n=10)[7] if len(lens) >= 10 else 40

    # 組み立て
    out, para = [], ""
    last_heading = None
    pending = []  # まだ出していない図表の題
    caption_tail_ok = True

    def flush():
        nonlocal para, caption_tail_ok
        para = re.sub(r"（出典[:：][^）]*）", "", para)  # 図の出典の注記
        if para.strip() and keep_paragraph(para.strip()):
            out.append(para.strip())
        para = ""
        if pending:
            out.extend(f"［{c}］" for c in pending)
            pending.clear()
        caption_tail_ok = True

    for l, t in zip(lines, typ):
        s = l.strip()
        if t in ("noise", "blank"):
            continue
        if t == "heading":
            flush()
            if s.startswith("<<<H2 "):
                lv, s = 2, s[6:-3]
            else:
                lv = heading_level(s)
            h = re.sub(r"\s+", " ", s)
            key = re.sub(r"\s+", "", h.translate(FW))
            if key == last_heading:
                continue  # 同じ見出しの繰り返し（章扉と本文の 1 ページ目など）
            last_heading = key
            out.append("#" * lv + " " + h)
            continue
        if t == "caption":
            # 図表の題は文の途中に挟まることがあるので、段落が終わってから出す。
            # 題が助詞などで終わり、次の行に続きがある（2 行の題）ときはつなぐ
            pending.append(re.sub(r"\s+", " ", s))
            caption_tail_ok = True
            continue
        if pending and pending[-1].endswith(("における", "の", "と", "および", "別")) and len(s) <= 25 \
                and not s.endswith(("。", "．")) and caption_tail_ok:
            pending[-1] += s
            caption_tail_ok = False
            continue
        caption_tail_ok = False
        # 箇条書き・段落頭の字下げ
        starts_new = bool(re.match(r"^(・|●|○|■|◆|-\s|－|[①-⑳]|\(\d+\)|（\d+）)", s)) or l.startswith(("　", " "))
        if starts_new:
            flush()
        if para and para[-1].isascii() and para[-1].isalnum() and s[0].isascii() and s[0].isalnum():
            para += " " + s
        else:
            para += s
        # 行が短く文末で終わる → 段落の終わり
        if s.endswith(tuple("。．")) and len(s) < full * 0.8:
            flush()
    flush()

    title = cfg["title"]
    return f"# {title}\n\n" + "\n\n".join(out) + "\n"


# ---------- チャンク分割 ----------
def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。．])", text)
    return [p for p in parts if p.strip()]


def chunk_markdown(md: str) -> list[dict]:
    blocks = [b.strip() for b in md.split("\n\n") if b.strip()]
    sections, cur = [], {"headings": [], "body": []}
    for b in blocks:
        if b.startswith("#"):
            if cur["body"]:
                sections.append(cur)
                cur = {"headings": [], "body": []}
            cur["headings"].append(b)
        else:
            cur["body"].append(b)
    if cur["body"] or cur["headings"]:
        sections.append(cur)

    chunks = []
    for sec in sections:
        head = "\n".join(sec["headings"])
        label = sec["headings"][-1].lstrip("# ").strip() if sec["headings"] else ""
        pieces, buf = [], ""
        for para in sec["body"]:
            units = [para] if len(para) <= MAX_CHARS else split_sentences(para)
            for u in units:
                while len(u) > MAX_CHARS * 1.5:  # 句点のない極端に長い断片
                    if buf:
                        pieces.append(buf)
                        buf = ""
                    pieces.append(u[:MAX_CHARS])
                    u = u[MAX_CHARS:]
                if buf and len(buf) + len(u) > MAX_CHARS:
                    pieces.append(buf)
                    buf = ""
                buf = (buf + ("\n" if buf and u is para else "") + u)
        if buf:
            pieces.append(buf)
        # 短すぎる最後の断片は前とまとめる
        if len(pieces) >= 2 and len(pieces[-1]) < MIN_CHARS:
            last = pieces.pop()
            pieces[-1] += last
        for i, p in enumerate(pieces):
            h = head if i == 0 else (sec["headings"][-1] if sec["headings"] else "")
            content = (h + "\n" + p).strip() if h else p.strip()
            chunks.append({"heading": label, "content": content})
        if not pieces and head:
            chunks.append({"heading": label, "content": head})

    # 本文の短いチャンク（見出しだけ・1 文だけ）は次のチャンクとまとめる
    merged = []
    for c in chunks:
        if merged and len(re.sub(r"^#.*$", "", merged[-1]["content"], flags=re.M).strip()) < MIN_CHARS * 0.5 \
                and len(merged[-1]["content"]) + len(c["content"]) <= MAX_CHARS * 1.4:
            merged[-1] = {"heading": c["heading"], "content": merged[-1]["content"] + "\n" + c["content"]}
        else:
            merged.append(c)
    return merged


def main():
    CLEAN.mkdir(parents=True, exist_ok=True)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    rows = []
    for cfg in DOCS:
        stem = pathlib.Path(cfg["pdf_name"]).stem
        if only and stem not in only:
            continue
        md = clean_doc(cfg)
        manual = ROOT / "scripts" / "manual" / f"{stem}.md"
        if manual.exists():
            # PDF の文字認識（OCR）が崩れている論文は、生テキストを手作業で並べ直した版を使う（scripts/manual/README.md）
            (CLEAN / f"{stem}.auto.md").write_text(md, encoding="utf-8")
            md = manual.read_text(encoding="utf-8")
        (CLEAN / f"{stem}.md").write_text(md, encoding="utf-8")
        chunks = chunk_markdown(md)
        with open(CHUNKS / f"{stem}.jsonl", "w", encoding="utf-8") as f:
            for i, c in enumerate(chunks):
                f.write(json.dumps({"pdf_name": cfg["pdf_name"], "chunk_index": i, **c}, ensure_ascii=False) + "\n")
        lens = [len(c["content"]) for c in chunks]
        rows.append([cfg["pdf_name"], len(chunks), sum(lens), round(statistics.mean(lens)), max(lens), min(lens)])
        print(f"{cfg['pdf_name']:24s} chunks={len(chunks):4d} chars={sum(lens):6d} avg={rows[-1][3]} max={max(lens)} min={min(lens)}")
    if not only:
        with open(CHUNKS / "summary.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pdf_name", "chunks", "chars", "avg_chars", "max_chars", "min_chars"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
