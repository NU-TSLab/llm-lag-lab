from langchain_community.vectorstores import PGVector
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# --- 接続設定 ---
CONNECTION_STRING = "postgresql://postgres:uytrewq@localhost:5432/ragdb"
COLLECTION_NAME = "my_docs"

# --- 埋め込みモデルの準備 ---
embedding_model = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base")

# --- ベクトルDBに接続 ---
vectorstore = PGVector.from_existing_index(
    embedding=embedding_model,
    collection_name=COLLECTION_NAME,
    connection_string=CONNECTION_STRING
)

# --- 質問入力 ---
query = input("質問を入力してください: ")

# --- 類似検索（k件取得） ---
retrieved_docs = vectorstore.similarity_search(query, k=3)
context = "\n\n".join(doc.page_content for doc in retrieved_docs)

# --- RakutenAI モデルの読み込み ---
model_path = "./RakutenAI-2.0-8x7B-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- プロンプト作成＆応答生成 ---
prompt = f"以下は論文の抜粋です。\n{context}\n\nユーザーの質問: {query}\nアシスタント:"

inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=256,
        max_length=2048,  
        pad_token_id=tokenizer.eos_token_id
    )
response = tokenizer.decode(output[0], skip_special_tokens=True).split("アシスタント:")[-1].strip()

print("\n🧠 回答:")
print(response)
