# pdf_processing_and_embedding.py

import os
import re
import pdfplumber
import torch
from transformers import AutoModel, AutoTokenizer
import psycopg2
from dotenv import load_dotenv

# .envファイルの読み込み
load_dotenv()
CONNECTION_STRING = os.getenv("PGVECTOR_CONNECTION_STRING")

# デバイスの設定
device = "cuda" if torch.cuda.is_available() else "cpu"

# ✅ モデルのロード
print("✅ モデル 'pfnet/plamo-embedding-1b' をロード中...")
tokenizer = AutoTokenizer.from_pretrained("pfnet/plamo-embedding-1b", trust_remote_code=True)
model = AutoModel.from_pretrained("pfnet/plamo-embedding-1b", trust_remote_code=True).to(device)
print("✅ モデルの初期化完了")

# ✅ PDFファイルのテキスト抽出関数
def pdf_to_text(file_path):
    try:
        with pdfplumber.open(file_path) as pdf:
            text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text.replace("\n", " ") + " "
        return text.strip()
    except Exception as e:
        print(f"❌ PDF読み込みエラー: {e}")
        return ""

# ✅ チャンク化関数
def split_into_chunks(text):
    chunks = re.split(r"(\d+\.)", text)
    processed_chunks = []
    for i in range(1, len(chunks), 2):
        section_number = chunks[i].strip()
        section_content = chunks[i + 1].strip() if i + 1 < len(chunks) else ""
        if section_content:
            processed_chunks.append(f"{section_number} {section_content}")
    return processed_chunks

# ✅ データベースへの保存
def save_to_db(content, embedding):
    try:
        connection = psycopg2.connect(CONNECTION_STRING)
        cursor = connection.cursor()
        cursor.execute("""
            INSERT INTO documents (content, embedding) 
            VALUES (%s, %s);
        """, (content, embedding))
        connection.commit()
        cursor.close()
        connection.close()
        print("✅ データ保存完了")
    except Exception as e:
        print(f"❌ データ保存エラー: {e}")

# ✅ 埋め込み生成関数
def generate_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    with torch.no_grad():
        embedding = model.encode_document(text, tokenizer).squeeze()
    print(f"✅ 埋め込み生成 - 次元数: {embedding.shape[0]}")  # ここで次元数を出力する
    return embedding.cpu().tolist()


# ✅ メイン処理
def main():
    pdf_path = "/home/ts-lab/Master-summary/16_0006.pdf"
    print("✅ PDFのテキストを抽出中...")
    text = pdf_to_text(pdf_path)

    if not text:
        print("❌ PDFのテキストが空です。終了します。")
        return

    print(f"抽出したテキストの最初の100文字: {text[:100]}")

    # チャンク化
    chunks = split_into_chunks(text)
    print(f"作成したチャンク数: {len(chunks)}")

    # 埋め込み生成とデータ保存
    for chunk in chunks:
        embedding = generate_embedding(chunk)
        save_to_db(chunk, embedding)

if __name__ == "__main__":
    main()
