import psycopg2
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
import torch

# DB接続情報
PGVECTOR_CONNECTION_STRING = "postgresql://postgres:uytrewq@localhost:5432/ragdb"

# Plamo埋め込みモデルの読み込み（GPU指定）
MODEL_NAME = "pfnet/plamo-embedding-1b"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# 埋め込み関数
def get_embedding(text: str) -> list[float]:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        vec = outputs.last_hidden_state[:, 0, :]
        return vec.squeeze().tolist()

# DBから全lemmaを取得し、ベクトル化してUPDATE
def embed_all_lemmas():
    conn = psycopg2.connect(PGVECTOR_CONNECTION_STRING)
    cur = conn.cursor()

    cur.execute("SELECT id, lemma FROM vocab_difficulty WHERE vector IS NULL;")
    rows = cur.fetchall()

    print(f"{len(rows)} 件の語彙をベクトル化します...")

    for i, (_id, lemma) in enumerate(tqdm(rows)):
        try:
            vec = get_embedding(lemma)
            cur.execute(
                "UPDATE vocab_difficulty SET vector = %s WHERE id = %s;",
                (vec, _id)
            )
            # 🔁 100件ごとに保存
            if i % 100 == 0:
                conn.commit()
        except Exception as e:
            print(f"❌ {lemma} の埋め込みに失敗: {e}")

    conn.commit()  # 最後に念のため
    cur.close()
    conn.close()
    print("✅ 全ベクトル更新が完了しました。")

if __name__ == "__main__":
    embed_all_lemmas()
