# 従来の例文に保存されたベクトルと、今の PLaMo の出力が一致するか（読むだけ）
import sys, os, psycopg2, numpy as np, torch
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import specialized_utils as su
from embedding_utils import PlamoEmbedder
torch.set_num_threads(12)
e = PlamoEmbedder()
cur = psycopg2.connect(su.PGVECTOR_CONNECTION_STRING).cursor()
cur.execute("select id, text, vector from sentence_difficulty order by id limit 3"); 
for i, t, v in cur.fetchall():
    a = np.array(e.encode(t)); b = np.array(su._parse_vector(v))
    print(i, t[:20], "cos", round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 5), "dim", a.shape, b.shape)
cur.execute("select term, embedding from technical_terms where term='交通'"); t, v = cur.fetchone()
a = np.array(e.encode(t)); b = np.array(su._parse_vector(v)); print(t, "cos", round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 5))
