import os
import torch
import psycopg2
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
from dotenv import load_dotenv
from threading import Thread
import time
import subprocess
import pandas as pd
from datetime import datetime

# .envファイルの読み込み
load_dotenv()
CONNECTION_STRING = os.getenv("PGVECTOR_CONNECTION_STRING")

# デバイスの設定
device = "cuda" if torch.cuda.is_available() else "cpu"

# ✅ モデルのロード
print("✅ モデル 'pfnet/plamo-embedding-1b' をロード中...")
embed_tokenizer = AutoTokenizer.from_pretrained("pfnet/plamo-embedding-1b", trust_remote_code=True)
embed_model = AutoModel.from_pretrained("pfnet/plamo-embedding-1b", trust_remote_code=True).to(device)
print("✅ 埋め込みモデルの初期化完了")

print("✅ RakutenAI モデルをロード中...")
rakuten_tokenizer = AutoTokenizer.from_pretrained("./RakutenAI-2.0-8x7B-instruct", use_fast=False)
rakuten_model = AutoModelForCausalLM.from_pretrained(
    "./RakutenAI-2.0-8x7B-instruct",
    torch_dtype=torch.float16,
    device_map="auto"
)
print("✅ RakutenAI モデルの初期化完了")

# ✅ 埋め込み生成関数
def generate_embedding(text):
    inputs = embed_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    with torch.no_grad():
        embedding = embed_model.encode_document(text, embed_tokenizer).squeeze().to(device)
    return embedding

# ✅ データベース検索関数
def search_db(query_embedding):
    try:
        connection = psycopg2.connect(CONNECTION_STRING)
        cursor = connection.cursor()
        cursor.execute("SELECT content, embedding FROM documents;")
        rows = cursor.fetchall()
        similarities = []

        for content, embedding in rows:
            # デバイスを統一する
            embedding_tensor = torch.tensor(eval(embedding), device=query_embedding.device)
            similarity = F.cosine_similarity(query_embedding, embedding_tensor.unsqueeze(0)).item()
            similarities.append((content, similarity))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:3]

    except Exception as e:
        print(f"❌ データ検索エラー: {e}")
        return []


# ✅ RakutenAI 応答生成
def generate_response(context, user_input):
    # プロンプト設定
    system_prompt = (
        "あなたは親しみやすく丁寧に応答するアシスタントです。\n"
        "提供する情報は信頼性が高く、根拠が明確であるべきです。\n"
        "ここでの対話における研究などは、データベース内にある研究を指すものとします\n"
        "回答は長すぎず短すぎない簡潔なものを目指してください\n"
        #"データベースに該当する情報が見つからなかった場合は、「申し訳ありませんが、現在その情報は提供できません。」と明記したうえで答えてください\n"
        "質問が曖昧な場合は、必要に応じて確認質問を挿入してください。\n"
    )

    # コンテキストがある場合
    if context:
        context = f"関連情報:\n{context}\n"

    # プロンプト生成
    prompt = f"{system_prompt}\nユーザーの質問: {user_input}\n{context}アシスタント:"
    
    inputs = rakuten_tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    generated_ids = input_ids.clone()

    print("応答生成中...")  # 応答生成中のステータス表示

    with torch.no_grad():
        for _ in range(256):
            outputs = rakuten_model(input_ids=generated_ids)
            next_token_logits = outputs.logits[:, -1, :]
            next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
            if next_token_id.item() == rakuten_tokenizer.eos_token_id:
                break
            generated_ids = torch.cat([generated_ids, next_token_id], dim=1)

    response = rakuten_tokenizer.decode(generated_ids[0], skip_special_tokens=True).split("アシスタント:")[-1].strip()
    return response

# ✅ メイン処理
def main():
    print("質問を入力してください（q で終了）")
    while True:
        query = input("ユーザー > ")
        if query.strip().lower() == "q":
            break

        with torch.no_grad():
            query_embedding = generate_embedding(query)

        # データベース検索
        results = search_db(query_embedding)

        if results:
            print("✅ ヒットしたチャンク:")
            for idx, (content, _) in enumerate(results, start=1):
                print(f"{idx}. {content}\n")

            context = "\n".join([content for content, _ in results])
            response = generate_response(context, query)
        else:
            print("❌ 該当するデータが見つかりませんでした。RakutenAIによる応答生成を行います。")
            response = generate_response("", query)

        print(f"アシスタント > {response}")

if __name__ == "__main__":
    main()
