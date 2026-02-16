# specialized_utils.py
# - NERで固有名詞を抽出
# - technical_terms テーブルから専門語彙難易度を取得

import re
import psycopg2
import os


DEBUG = os.getenv("SPECIALIZED_DEBUG", "0") == "1"

def _dprint(msg: str):
    if DEBUG:
        print(f"[SPECIALIZED] {msg}")

PGVECTOR_CONNECTION_STRING = "postgresql://postgres:uytrewq@localhost:5432/ragdb"

def vec_literal(v):
    return "[" + ", ".join(f"{x:.7f}" for x in v) + "]"

def extract_named_entities(text: str):
    try:
        import spacy
        try:
            nlp = spacy.load("ja_ginza")
        except Exception:
            return simple_np_candidates(text)

        doc = nlp(text)

        # ラベル制限を撤廃（全部取る）
        ents = [ent.text for ent in doc.ents]

        # もしそれでも空なら名詞句・名詞fallback
        if not ents:
            noun_chunks = [ch.text for ch in getattr(doc, "noun_chunks", [])]
            noun_tokens = [
                t.text for t in doc
                if t.pos_ in {"NOUN", "PROPN"}
                and len(t.text) >= 2
                and not t.text.isdigit()
            ]
            ents = noun_chunks + noun_tokens

        # NERの名詞句・名詞トークンをまとめた直後
        ents = [e.strip() for e in ents if e.strip()]
        _dprint(f"NER terms(before dedupe)={ents}")

        # ① 重複・表記ゆれを統合（長い語優先で整理）
        ents = dedupe_specialized_terms(ents)

        # ② 上限件数をかける（必要なら）
        ents = ents[:20]

        _dprint(f"NER terms(after  dedupe)={ents}")
        return ents

    except Exception as e:
        cands = simple_np_candidates(text)
        _dprint(f"NER失敗({e.__class__.__name__}): fallback(before dedupe) -> {cands}")

        # ★ 同じく適用
        cands = dedupe_specialized_terms(cands)

        _dprint(f"fallback(after  dedupe) -> {cands}")
        return cands


def simple_np_candidates(text: str):
    tokens = re.split(r"[、。・,.\s/()［］\[\]{}<>「」『』【】…!:;?]+", text)
    cands = [t for t in tokens if len(t) >= 2 and not re.fullmatch(r"\d+", t)]
    stop = {"これ", "それ", "あれ", "こと", "もの", "ため", "ところ"}
    return [t for t in cands if t not in stop]


def _parse_vector(v):
    """pgvector via psycopg2 may return list/tuple or a '[...]' string."""
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    if isinstance(v, str):
        s = v.strip().strip('[]')
        if not s:
            return []
        return [float(x) for x in s.split(',')]
    return []


def _cosine_similarity(a, b):
    import math
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)

# === 追記：一般語ゲートと類似ガード ===
def _is_general_word(cur, term: str) -> bool:
    """
    一般語（頻出 or 低難易度）なら True。
    ここでは例として vocab_difficulty テーブルを想定：
      - columns: lemma, difficulty(int 1-5), freq_rank(int; small=高頻度)
    手元のDB名に合わせて調整してください。
    """
    try:
        cur.execute("""
            SELECT difficulty, freq_rank
            FROM public.vocab_difficulty
            WHERE lemma = %s
            LIMIT 1
        """, (term,))
        row = cur.fetchone()
        if not row:
            return False
        diff, rank = row[0], row[1]
        # ★基準はお好みで調整：
        #   - 低難易度（★1〜2）を一般語扱い
        #   - あるいは 頻度上位（例：5万位以内）を一般語扱い
        if (diff is not None and diff <= 2) or (rank is not None and rank <= 50000):
            return True
        return False
    except Exception:
        # テーブル未整備なら“ないものは一般語ではない”として進む
        return False

def _ngrams(s: str, n: int = 2):
    return {s[i:i+n] for i in range(len(s)-n+1)} if len(s) >= n else {s}

def _jaccard_bi(a: str, b: str) -> float:
    na, nb = _ngrams_bi(a, 2), _ngrams_bi(b, 2)
    u = len(na | nb)
    return (len(na & nb) / u) if u else 0.0


def get_specialized_difficulty_for_terms(terms, embedder) -> float:
    print(f"[DEBUG] called with terms={terms}")
    if not terms:
        return 0.0

    conn = psycopg2.connect(PGVECTOR_CONNECTION_STRING)
    cur = conn.cursor()
    adopted = []
    detail_log = []

    try:
        exact_hits = 0

        for t in terms:
            #  危険文字・制御文字・絵文字などを除去
            import re, unicodedata
            t_clean = re.sub(r"[^\wぁ-んァ-ン一-龥ー・]", "", t)
            t_clean = unicodedata.normalize("NFKC", t_clean).strip()
            if not t_clean:
                print(f"[DEBUG] スキップ（空or無効）: '{t}'")
                continue

            try:
                # --- 完全一致 ---
                cur.execute("SELECT freq_level FROM technical_terms WHERE term=%s", (t_clean,))
                row = cur.fetchone()
            except Exception as e:
                print(f"[DEBUG] SQLエラー(完全一致): '{t_clean}' ({e}) → スキップ")
                cur.connection.rollback()
                continue

            if row:
                diff_used = int(row[0])
                adopted.append(diff_used)
                exact_hits += 1
                msg = f"✅ 完全一致: '{t_clean}' → 難易度 {diff_used}"
                detail_log.append(msg)
                print(f"[DEBUG] {msg}")
                continue

            # --- 類似一致 ---
            try:
                vec = embedder.encode(t_clean)
                cur.execute(
                    """
                    SELECT term, freq_level, embedding
                    FROM public.technical_terms
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <-> %s::vector
                    LIMIT 1;
                    """,
                    (vec_literal(vec),)
                )
                row = cur.fetchone()
            except Exception as e:
                print(f"[DEBUG] SQLエラー(類似検索): '{t_clean}' ({e}) → スキップ")
                cur.connection.rollback()
                continue

            if not row:
                msg = f"⚠️ 一致なし: '{t_clean}' → 難易度=0"
                adopted.append(0)
                detail_log.append(msg)
                print(f"[DEBUG] {msg}")
                continue

            near_term, diff_raw, emb_db = row[0], row[1], row[2]
            emb_db = _parse_vector(emb_db)
            sim = _cosine_similarity(vec, emb_db)

            

            COS_MIN = 0.50   # 類似度がこれ未満ならノイズとして不採用
            GAMMA = 1.0      # 減衰の強さ（1.0標準, 1.2強め, 0.8緩め）

            def _dynamic_decrease(base_diff: int, sim: float, gamma: float = GAMMA) -> float:
                # base_diffを上限として、cos類似度に応じて下げる
                # sim=1.0 → base_diffそのまま, sim=0.0 → 1.0
                return 1.0 + (float(base_diff) - 1.0) * (sim ** gamma)

            # --- 一般語チェック（★1〜2はスキップ） ---
            is_general = False
            try:
                cur.execute("""
                    SELECT difficulty FROM public.vocab_difficulty
                    WHERE lemma = %s
                    LIMIT 1
                """, (near_term,))
                vocab_row = cur.fetchone()
                if vocab_row and vocab_row[0] is not None and int(vocab_row[0]) <= 2:
                    is_general = True
            except Exception as e:
                print(f"[DEBUG] _is_general_wordスキップ ({e})")
                cur.connection.rollback()
                is_general = False

            if is_general:
                msg = f"⚪ 一般語スキップ: '{near_term}'（語彙難易度={vocab_row[0] if vocab_row else 'N/A'}）"
                print(f"[DEBUG] {msg}")
                detail_log.append(msg)
                adopted.append(0)
                continue

            # --- 類似度が低すぎる場合は不採用 ---
            if sim < COS_MIN:
                msg = f"⚪ 類似度低: '{t_clean}' ≈ '{near_term}' (sim={sim:.2f}) → 難易度=0"
                print(f"[DEBUG] {msg}")
                detail_log.append(msg)
                adopted.append(0)
                continue

            # --- 類似度に応じて辞書難易度を減衰させる ---
            base_diff = int(diff_raw)
            dyn_diff = _dynamic_decrease(base_diff, sim, GAMMA)
            dyn_diff = round(dyn_diff, 2)

            adopted.append(dyn_diff)
            msg = f"🔹 類似一致(採用): '{t_clean}' ≈ '{near_term}' (sim={sim:.2f}) → 難易度 {dyn_diff:.2f}"
            print(f"[DEBUG] {msg}")
            detail_log.append(msg)


        # --- ロバスト化（低難易度文で過大評価しない） ---
        adopted_nonzero = [d for d in adopted if d > 0]
        if exact_hits == 0 and len(adopted_nonzero) <= 1:
            print("[DEBUG] low-robust: exact=0 & adopted<=1 → 全体を0寄せ")
            adopted = [0 for _ in adopted]

        # --- 冪重み平均 ---
        def level_weight(level: int, gamma: float = 0.35) -> float:
            return (level + 1) ** gamma
        wsum = sum(level_weight(d) for d in adopted)
        avg = 0.0 if wsum == 0.0 else sum(d * level_weight(d) for d in adopted) / wsum
        avg = round(float(avg), 2)

        print("\n[SPECIALIZED] === 詳細結果 ===")
        for line in detail_log:
            print("[SPECIALIZED]", line)
        print(f"[SPECIALIZED] 専門語彙平均難易度: {avg}\n")
        return avg

    finally:
        cur.close()
        conn.close()



# ============================================================
# ✅ 重複除去ユーティリティ（汎用・ストップワード不要）
# ============================================================
import unicodedata
from difflib import SequenceMatcher

def _normalize_term(t: str) -> str:
    import re
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"^[\s\d①-⑳一二三四五六七八九十〇]+[.)．、）]?\s*", "", t)
    t = re.sub(r"\s+", "", t)
    t = re.sub(r"[^0-9A-Za-zぁ-んァ-ン一-龥ー・]", "", t)
    return t

def _ngrams_bi(s: str, n: int = 2):
    return {s[i:i+n] for i in range(len(s)-n+1)} if len(s) >= n else {s}

def _near_duplicate(a: str, b: str, thr_sim: float = 0.95, thr_jacc: float = 0.9) -> bool:
    if SequenceMatcher(None, a, b).ratio() >= thr_sim:
        return True
    na, nb = _ngrams(a), _ngrams(b)
    jacc = len(na & nb) / max(1, len(na | nb))
    return jacc >= thr_jacc

def dedupe_specialized_terms(terms: list[str], sim_threshold: float = 0.95, jacc_threshold: float = 0.9) -> list[str]:
    """
    固定ストップワードなしで重複を削除。
      - 正規化して完全重複を除外
      - 最長語優先（包含された短語を除外）
      - ほぼ同じ語（アプローチ vs ア プローチなど）を統合
    """
    if not terms:
        return []

    # 正規化
    normalized = [(_normalize_term(t), t) for t in terms if len(t.strip()) >= 2]
    normalized = [(n, o) for n, o in normalized if n]  # 空除外
    seen = {}
    for n, o in normalized:
        if n not in seen:
            seen[n] = o

    # 長い語を優先して走査
    sorted_terms = sorted(seen.items(), key=lambda x: len(x[0]), reverse=True)
    kept = []

    for n, o in sorted_terms:
        drop = False
        for kn, _ in kept:
            if n in kn or _near_duplicate(n, kn, sim_threshold, jacc_threshold):
                drop = True
                break
        if not drop:
            kept.append((n, o))

    # 元の順序に戻す
    order = {t: i for i, t in enumerate(terms)}
    kept_sorted = sorted([o for _, o in kept], key=lambda x: order.get(x, 1e9))
    return kept_sorted
