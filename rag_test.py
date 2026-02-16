# rag_plamo_rakutenai.py

import os
import torch
import psycopg2
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
from dotenv import load_dotenv

# .envファイルの読み込み
load_dotenv()
CONNECTION_STRING = os.getenv("PGVECTOR_CONNECTION_STRING")

# デバイスの設定
device = "cuda" if torch.cuda.is_available() else "cpu"

# ✅ ベクトルモデルのロード
print("✅ モデル 'pfnet/plamo-embedding-1b' をロード中...")
embedding_tokenizer = AutoTokenizer.from_pretrained("pfnet/plamo-embedding-1b", trust_remote_code=True)
embedding_model = AutoModel.from_pretrained("pfnet/plamo-embedding-1b", trust_remote_code=True).to(device)
print("✅ ベクトルモデルの初期化完了")

# ✅ 応答生成モデルのロード
print("✅ RakutenAI 応答生成モデルのロード中...")
llm_tokenizer = AutoTokenizer.from_pretrained("./RakutenAI-2.0-8x7B-instruct", use_fast=False)
llm_model = AutoModelForCausalLM.from_pretrained("./RakutenAI-2.0-8x7B-instruct", torch_dtype=torch.float16, device_map="auto")
print("✅ 応答生成モデルの初期化完了")

# ✅ データベース接続関数
def connect_db():
    try:
        connection = psycopg2.connect(CONNECTION_STRING)
        print("✅ データベースに接続成功")
        return connection
    except Exception as e:
        print(f"❌ データベース接続エラー: {e}")
        return None

# ✅ ベクトル検索関数
def search_db(query_embedding):
    connection = connect_db()
    if not connection:
        return []

    cursor = connection.cursor()
    similarities = []
    try:
        cursor.execute("SELECT content, embedding FROM documents;")
        rows = cursor.fetchall()

        for content, embedding in rows:
            embedding_tensor = torch.tensor(embedding, device=device)
            similarity = F.cosine_similarity(query_embedding, embedding_tensor.unsqueeze(0)).item()
            similarities.append((content, similarity))

        # 類似度でソートして上位3件を返す
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:3]

    except Exception as e:
        print(f"❌ データ検索エラー: {e}")
        return []
    finally:
        cursor.close()
        connection.close()

# ✅ 応答生成関数
def generate_response(context, query):
    prompt = f"""以下はユーザーとアシスタントの会話です。
ユーザーの質問: {query}
参考文書:
{context}

アシスタント:"""

    inputs = llm_tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    generated_ids = input_ids.clone()
    max_new_tokens = 256

    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = llm_model(input_ids=generated_ids)
            next_token_logits = outputs.logits[:, -1, :]
            next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
            if next_token_id.item() == llm_tokenizer.eos_token_id:
                break
            generated_ids = torch.cat([generated_ids, next_token_id], dim=1)

    response = llm_tokenizer.decode(generated_ids[0], skip_special_tokens=True).split("アシスタント:")[-1].strip()
    return response

# ✅ メイン処理
def main():
    print("質問を入力してください（q で終了）")
    while True:
        query = input("ユーザー > ")
        if query.strip().lower() == "q":
            break

        # クエリをベクトル化
        with torch.no_grad():
            query_embedding = embedding_model.encode_query(query, embedding_tokenizer).squeeze()

        # DB検索
        results = search_db(query_embedding)

        if not results:
            # データベースにヒットしなかった場合は一般的な応答生成
            print("🔍 データベースにヒットせず、一般的な応答生成")
            response = generate_response("", query)
        else:
            # データベースにヒットした場合の応答生成
            context = "\n\n".join([f"類似度: {sim:.4f} | 内容: {content}" for content, sim in results])
            print(f"✅ ヒットしたチャンク:{context}")
            response = generate_response(context, query)

        print(f"アシスタント > {response}")

if __name__ == "__main__":
    main()
