import os
import csv
import pdfplumber
import spacy
import re
from collections import defaultdict

# GiNZAモデルを読み込み
nlp = spacy.load("ja_ginza")

# 実行ディレクトリ（PDFと同じ場所にスクリプトがある前提）
current_dir = os.path.dirname(os.path.abspath(__file__))
pdf_dir = os.path.join(current_dir, "syudouronbun")
output_csv = os.path.join(current_dir, "ner_frequency.csv")
term_freq = defaultdict(int)

# 長文分割（1000文字ごと）
def split_text(text, max_len=1000):
    return [text[i:i + max_len] for i in range(0, len(text), max_len)]

# 除外ルール関数（Trueなら除外）
def is_noise(term):
    if not term:
        return True
    if term.isdigit():
        return True
    if re.fullmatch(r"^[\d\W]+$", term):  # 記号や数字だけ
        return True
    if any(ng in term for ng in ["図", "表", "番号", "参考文献", "参考", "例", "コード"]):
        return True
    if len(term) <= 1 or len(term) > 30:
        return True
    if re.fullmatch(r"[A-Za-z0-9,.\-\\/\s]+", term):
        return True
    if re.search(r"(January|February|March|April|May|June|July|August|September|October|November|December)", term):
        return True
    if re.search(r"\d{1,4}[A-Za-z]{2,}", term):
        return True
    if "-" in term and re.search(r"\w+-\w+", term):
        return True
    return False

# PDFを全ファイル処理
for filename in os.listdir(pdf_dir):
    if not filename.lower().endswith(".pdf"):
        continue

    path = os.path.join(pdf_dir, filename)
    print(f"📄 処理中: {filename}")

    try:
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if not page_text:
                    continue

                chunks = split_text(page_text)
                for chunk_num, chunk in enumerate(chunks):
                    try:
                        doc = nlp(chunk)
                        for ent in doc.ents:
                            term = ent.text.strip()
                            if is_noise(term):  # 🔸クリーニング判定
                                continue
                            term_freq[term] += 1
                    except Exception as e:
                        print(f"  ⚠ NERエラー（スキップ）: {e}")
    except Exception as e:
        print(f"❌ PDF読み込みエラー（{filename}）: {e}")

# 最終的にCSVに保存
with open(output_csv, mode="w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Term", "Frequency"])
    for term, freq in sorted(term_freq.items(), key=lambda x: -x[1]):
        writer.writerow([term, freq])

print(f"\n✅ 完了！ → 結果を '{output_csv}' に保存しました。")
