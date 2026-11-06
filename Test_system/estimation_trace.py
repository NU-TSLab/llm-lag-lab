# ▶️ estimation_trace.py
# - 理解度推定（main_level_2.py と同じ方法）の過程を、管理者画面で確認できる形で記録する
# - 計算は既存の specialized_utils.py / main_level_2.py と同じ。既存ファイルは関数が数値しか返さないため、
#   同じ手順をここに書き写し、途中の値（引っかかった語・近い例文・式の各項）を残す
# - 書き写した計算が元の関数と一致することは tests/check_estimation_trace.py で確認する

import re
import unicodedata

import psycopg2

import specialized_utils as su  # 既存（変更しない）。DB 接続先・抽出・重複除去はこちらをそのまま使う

TRACE_VERSION = "trace-2026-11-06a"  # 11-06: 近い例文にコサイン類似度を追加

# specialized_utils.get_specialized_difficulty_for_terms と同じ定数
COS_MIN = 0.50       # 近い専門用語との類似度がこれ未満なら不採用（0 点）
DECAY_GAMMA = 1.0    # 類似度による減衰の強さ
WEIGHT_GAMMA = 0.35  # 冪重み平均の重み (level + 1) ** WEIGHT_GAMMA
GENERAL_MAX = 2      # vocab_difficulty の難易度がこれ以下なら一般語として 0 点

# main_level_2.py の分類プロンプトに書かれている基準（LLM が判定する。ここでは参考として同じ基準を計算する）
LOW_SENTENCE_MAX, LOW_SPEC_MAX = 1.5, 1.0
HIGH_SENTENCE_GT, HIGH_SPEC_MIN = 2.4, 2.0
WEIGHT_SENTENCE, WEIGHT_SPEC = 0.6, 0.4


def sentence_trace(text: str, embedder, db_url: str, top_k: int = 5) -> dict:
    """文章難易度：入力文に近い例文 top_k 件（L2 距離）の難易度の平均（main_level_2.estimate_sentence_difficulty と同じ）。
    例文の選び方・平均は元のまま（L2 距離の順）で、参考としてコサイン類似度も記録する"""
    vec = embedder.encode(text)
    conn = psycopg2.connect(db_url)
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT id, text, difficulty, vector <-> %s::vector AS distance, vector FROM sentence_difficulty
            WHERE vector IS NOT NULL
            ORDER BY vector <-> %s::vector
            LIMIT %s;
        """, (vec, vec, top_k))
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()
    neighbors = [{"rank": i, "id": r[0], "text": r[1], "difficulty": r[2], "distance": round(float(r[3]), 4),
                  "similarity": round(su._cosine_similarity(vec, su._parse_vector(r[4])), 4)}
                 for i, r in enumerate(rows, start=1)]
    score = sum(n["difficulty"] for n in neighbors) / len(neighbors) if neighbors else 0.0
    return {
        "score": score,
        "top_k": top_k,
        "neighbors": neighbors,
        "formula": (f"({' + '.join(str(n['difficulty']) for n in neighbors)}) / {len(neighbors)} = {score:.2f}"
                    if neighbors else "近い例文なし → 0"),
    }


def term_extraction_trace(text: str) -> dict:
    """専門語彙の対象語：GiNZA の固有表現 → なければ名詞句・名詞（2文字以上）→ 重複除去 → 上位20語。
    最終的な語は specialized_utils.extract_named_entities の結果をそのまま使い、途中の候補だけをここで記録する"""
    final = su.extract_named_entities(text)
    info = {"terms": final, "method": None, "entities": [], "noun_chunks": [], "noun_tokens": [], "tokens": []}
    try:
        import spacy
        nlp = spacy.load("ja_ginza")  # model_server.py で読み込み済みのモデルを使い回す
        doc = nlp(text)
        info["entities"] = [{"text": e.text, "label": e.label_} for e in doc.ents]
        info["noun_chunks"] = [c.text for c in getattr(doc, "noun_chunks", [])]
        info["noun_tokens"] = [t.text for t in doc if t.pos_ in {"NOUN", "PROPN"} and len(t.text) >= 2 and not t.text.isdigit()]
        info["tokens"] = [{"text": t.text, "pos": t.pos_} for t in doc]
        info["method"] = "固有表現（GiNZA）" if info["entities"] else "名詞句・名詞（固有表現が見つからないため）"
    except Exception as e:  # GiNZA が使えないときは specialized_utils と同じく記号で区切った語
        info["method"] = f"記号で区切った語（GiNZA を使えないため: {type(e).__name__}）"
    return info


def _level_weight(level: float) -> float:
    return (level + 1) ** WEIGHT_GAMMA


def specialized_trace(terms: list[str], embedder) -> dict:
    """専門語彙難易度（specialized_utils.get_specialized_difficulty_for_terms と同じ計算）を、語ごとの判定つきで返す"""
    steps = []
    if not terms:
        return {"score": 0.0, "terms": steps, "exact_hits": 0, "low_robust_applied": False,
                "formula": "対象語なし → 0", "mean_terms": []}
    conn = psycopg2.connect(su.PGVECTOR_CONNECTION_STRING)
    cur = conn.cursor()
    adopted = []  # 平均に入る値（語の順）。スキップした語は入らない
    exact_hits = 0
    try:
        for t in terms:
            t_clean = re.sub(r"[^\wぁ-んァ-ン一-龥ー・]", "", t)
            t_clean = unicodedata.normalize("NFKC", t_clean).strip()
            step = {"term": t, "clean": t_clean}
            steps.append(step)
            if not t_clean:
                step.update(result="skip_invalid", value=None, note="空または無効な文字のみ → 計算に入れない")
                continue
            try:
                cur.execute("SELECT freq_level FROM technical_terms WHERE term=%s", (t_clean,))
                row = cur.fetchone()
            except Exception as e:
                cur.connection.rollback()
                step.update(result="skip_error", value=None, note=f"SQL エラー（完全一致）: {e}")
                continue
            if row:
                v = int(row[0])
                adopted.append(v)
                exact_hits += 1
                step.update(result="exact", matched=t_clean, freq_level=v, value=v,
                            note=f"専門用語辞書に完全一致（freq_level = {v}）→ {v}")
                continue
            try:
                vec = embedder.encode(t_clean)
                cur.execute("""
                    SELECT term, freq_level, embedding FROM public.technical_terms
                    WHERE embedding IS NOT NULL ORDER BY embedding <-> %s::vector LIMIT 1;
                """, (su.vec_literal(vec),))
                row = cur.fetchone()
            except Exception as e:
                cur.connection.rollback()
                step.update(result="skip_error", value=None, note=f"SQL エラー（類似検索）: {e}")
                continue
            if not row:
                adopted.append(0)
                step.update(result="no_match", value=0, note="辞書に近い語なし → 0")
                continue
            near, diff_raw = row[0], row[1]
            sim = su._cosine_similarity(vec, su._parse_vector(row[2]))
            step.update(matched=near, similarity=round(sim, 4), freq_level=int(diff_raw))
            general_level = None
            try:
                cur.execute("SELECT difficulty FROM public.vocab_difficulty WHERE lemma = %s LIMIT 1", (near,))
                vr = cur.fetchone()
                if vr and vr[0] is not None:
                    general_level = int(vr[0])
            except Exception:
                cur.connection.rollback()
            step["general_vocab_level"] = general_level
            if general_level is not None and general_level <= GENERAL_MAX:
                adopted.append(0)
                step.update(result="general", value=0,
                            note=f"近い語「{near}」は一般語（一般語彙の難易度 {general_level} ≤ {GENERAL_MAX}）→ 0")
                continue
            if sim < COS_MIN:
                adopted.append(0)
                step.update(result="low_similarity", value=0,
                            note=f"近い語「{near}」との類似度 {sim:.2f} < {COS_MIN} → 0")
                continue
            dyn = round(1.0 + (float(diff_raw) - 1.0) * (sim ** DECAY_GAMMA), 2)
            adopted.append(dyn)
            step.update(result="similar", value=dyn,
                        note=f"近い語「{near}」（freq_level {int(diff_raw)}）、類似度 {sim:.3f} → "
                             f"1 + ({int(diff_raw)} − 1) × {sim:.3f} = {dyn:.2f}")
    finally:
        cur.close()
        conn.close()

    # 完全一致が 0 語で、0 より大きい値が 1 語以下なら全体を 0 にする（易しい文での過大評価を防ぐ）
    nonzero = [d for d in adopted if d > 0]
    low_robust = exact_hits == 0 and len(nonzero) <= 1
    if low_robust:
        adopted = [0 for _ in adopted]
        for s in steps:
            if s.get("value") not in (None, 0):
                s["value_before_low_robust"] = s["value"]
                s["value"] = 0
    wsum = sum(_level_weight(d) for d in adopted)
    avg = 0.0 if wsum == 0.0 else sum(d * _level_weight(d) for d in adopted) / wsum
    avg = round(float(avg), 2)
    parts = [f"{d:g}×{_level_weight(d):.3f}" for d in adopted]
    formula = (f"Σ(値×重み) / Σ重み = ({' + '.join(parts)}) / ({' + '.join(f'{_level_weight(d):.3f}' for d in adopted)}) = {avg:.2f}"
               if adopted else "計算に入る語なし → 0")
    return {
        "score": avg, "terms": steps, "exact_hits": exact_hits, "low_robust_applied": low_robust,
        "mean_terms": [{"value": d, "weight": round(_level_weight(d), 4)} for d in adopted],
        "weight_formula": f"重み = (値 + 1) ^ {WEIGHT_GAMMA}",
        "formula": formula,
    }


def rule_reference(sentence: float, specialized: float) -> dict:
    """分類プロンプトに書かれた基準を数式どおりに当てはめた結果（参考。実際の判定は LLM が行う）"""
    if sentence <= LOW_SENTENCE_MAX and 0 <= specialized <= LOW_SPEC_MAX:
        threshold = "低"
    elif sentence > HIGH_SENTENCE_GT or specialized >= HIGH_SPEC_MIN:
        threshold = "高"
    else:
        threshold = "中"
    w = WEIGHT_SENTENCE * sentence + WEIGHT_SPEC * specialized
    weighted = "低" if w < 1 else ("中" if w < 2 else "高")
    return {
        "threshold_rule": threshold,
        "threshold_detail": (f"低：文章 ≤ {LOW_SENTENCE_MAX} かつ 専門語彙 ≤ {LOW_SPEC_MAX}（{sentence:.2f} / {specialized:.2f}）／"
                             f"高：文章 > {HIGH_SENTENCE_GT} または 専門語彙 ≥ {HIGH_SPEC_MIN}"),
        "weighted_value": round(w, 3),
        "weighted_rule": weighted,
        "weighted_detail": f"{WEIGHT_SENTENCE} × {sentence:.2f} + {WEIGHT_SPEC} × {specialized:.2f} = {w:.2f}"
                           f"（0〜1 低・1〜2 中・2〜3 高）",
    }
