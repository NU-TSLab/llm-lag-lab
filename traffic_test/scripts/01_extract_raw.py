# 01_extract_raw.py
# PDF/ 内の各論文から、ページごとのテキストを取り出して work/raw/<名前>.txt に保存する（整形前の生テキスト）。
#   - PyMuPDF の表検出（page.find_tables）で見つかった表の中の文字は除く（セルが 1 行ずつばらばらに出て本文に混ざるため）。
#     除いた表の数は work/raw/tables_removed.csv に記録する
#   - ページの境目には "<<<PAGE n>>>" を入れる
# 実行: ../rakuten-env/bin/python scripts/01_extract_raw.py   （traffic_test で）
import csv
import pathlib

import fitz  # PyMuPDF

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "work" / "raw"
OUT.mkdir(parents=True, exist_ok=True)


def page_text_without_tables(page) -> tuple[str, int]:
    try:
        tables = [fitz.Rect(t.bbox) for t in page.find_tables().tables]
    except Exception:  # 表検出に失敗したページは、そのまま全文を使う
        tables = []
    parts = []
    for x0, y0, x1, y1, text, _no, kind in page.get_text("blocks"):
        if kind != 0:  # 画像のブロック
            continue
        r = fitz.Rect(x0, y0, x1, y1)
        area = max(r.width * r.height, 1e-6)
        if any((r & t).width * (r & t).height / area > 0.5 for t in tables):
            continue
        parts.append(text if text.endswith("\n") else text + "\n")
    return "".join(parts), len(tables)


rows = []
for pdf in sorted((ROOT / "PDF").glob("*.pdf")):
    with fitz.open(pdf) as doc:
        parts, n_tables = [], 0
        for i, page in enumerate(doc, 1):
            text, n = page_text_without_tables(page)
            n_tables += n
            parts.append(f"<<<PAGE {i}>>>\n" + text)
        n_pages = len(doc)
    (OUT / (pdf.stem + ".txt")).write_text("\n".join(parts), encoding="utf-8")
    rows.append([pdf.name, n_pages, n_tables])
    print(f"{pdf.name:24s} pages={n_pages:4d} tables_removed={n_tables}")

with open(OUT / "tables_removed.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pdf_name", "pages", "tables_removed"])
    w.writerows(rows)
