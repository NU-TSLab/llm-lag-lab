import os
import csv
import pdfplumber
import spacy
from collections import defaultdict

# モデル読み込み
nlp = spacy.load("ja_ginza")

# 現在のディレクトリ
current_dir = os.path.dirname(os.path.abspath(__file__))
output_csv = os.path.join(current_dir, "ner_frequency.csv")
term_freq = defaultdict(int)

# 1000字ずつに分割
def split_text(text, max_len=1000):
    return [text[i:i + max_len] for i in range(0, len(text), max_len)]

# PDF処理
for filename in os.listdir(current_dir):
    if not filename.lower().endswith(".pdf"):
        continue

    path = os.path.join(current_dir, filename)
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
                            if term:
                                term_freq[term] += 1
                                # 🔍 デバッグ出力
                                print(f"  [抽出] {repr(term)}")
                    except Exception as e:
                        print(f"  NERエラー（スキップ）: {e}")
    except Exception as e:
        print(f"PDF読み込みエラー（{filename}）: {e}")

# 出力
with open(output_csv, mode="w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Term", "Frequency"])
    for term, freq in sorted(term_freq.items(), key=lambda x: -x[1]):
        writer.writerow([term, freq])

print(f"\n✅ 完了！ → '{output_csv}' に保存しました。")
