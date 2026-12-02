# ▶️ estimation_main_level_2.py（2026-12-02）
# - 理解度推定を、../../../main_level_2.py と同じ方式に戻す（model_server_v11.py が使う）。既存の estimation_*.py・specialized_utils.py は変更しない
# - main_level_2.py の推定（実際に応答に使われている方式）
#   1. 文章難易度：入力文を PLaMo で埋め込み、ragdb.sentence_difficulty（例文 75 件、難易度 1〜3）から
#      近い例文 5 件を選び、その難易度の平均（1〜3）。近さは main_level_2 と同じ L2 距離（pgvector の <->）
#   2. 専門語彙難易度：GiNZA の固有表現（なければ名詞句・名詞）を対象語にし、ragdb.technical_terms（67,165 語、freq_level 1〜3）と照らす
#      完全一致 → その難易度／一致しない → 埋め込みが最も近い語の難易度を類似度で減衰（1 + (難易度 − 1) × 類似度）
#      近い語が一般語（vocab_difficulty ≤ 2）または類似度 < 0.5 → 0
#      完全一致が 0 語で 0 より大きい語が 1 語以下なら全体を 0（易しい文での過大評価を防ぐ）
#      平均は冪重み平均 Σ(値 × (値+1)^0.35) / Σ(値+1)^0.35（0〜3）
#   3. 統合：2 つの値を main_level_2 の分類プロンプト（文言はそのまま）で LLM（gpt-oss-120b、GPTStateLLM と同じ呼び方）に渡し、
#      「理解度: 低/中/高」を出させる。読み取れなければ「中」（main_level_2 と同じ）
#   計算は Test_system/estimation_trace.py（main_level_2・specialized_utils を書き写したもの。一致は tests/check_estimation_trace.py で確認済み）を使う
# - main_level_2 との違い（今回の実験の決まりのため）
#   a. 一度出てきた専門語彙を除く：今回より前の、その参加者の質問文・応答文に出てきた語（と「〜って何」で意味を尋ねている語）は、
#      専門語彙の平均から除き、残りの語で 2 の計算（完全一致 0 語の補正・冪重み平均）をやり直す（estimation_seen.py と同じ決まり）
#   b. 分類の LLM がエラーのときは 2 秒後に 1 回だけ送り直し、それでも失敗したら「中」（main_level_2 は止まる）
#   c. 出力の読み取りは「理解度: 低」「理解度：低」のどちらも読む（main_level_2 の今の正規表現は半角の「:」だけ）
# - 近い例文の選び方は EXP_SENTENCE_METRIC で切り替えられる：l2（既定。main_level_2 と同じ）／cosine（コサイン類似度の上位 5 件）
#   埋め込みは正規化されていない（長さ約 189）ので、2 つは同じ例文を選ぶとは限らない。どちらでも、記録には両方の値を残す
# - 2026-12-02c（model_server_v12 が使う）：方式は同じまま、照らすデータを 11/9 に作り直した辞書・例文にし（DataV2）、
#   統合を LLM ではなく分類プロンプトの基準の計算にする（classify_rule）。v11（ragdb のデータ ＋ LLM）も同じ関数で動く
import os
import re
import sys
import time
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(os.path.dirname(HERE))  # Test_system（estimation_trace.py などがある）
sys.path.insert(0, TS)
sys.path.insert(0, HERE)

import psycopg2  # noqa: E402

import estimation_context  # noqa: E402
import estimation_seen  # noqa: E402
import estimation_trace as et  # noqa: E402
import specialized_utils as su  # noqa: E402

ML2_VERSION = "ml2-2026-12-02b"
SENTENCE_METRIC = os.getenv("EXP_SENTENCE_METRIC", "l2")
assert SENTENCE_METRIC in ("l2", "cosine"), SENTENCE_METRIC
TOP_K = 5
CLASSIFY_RE = re.compile(r"理解度\s*[:：]?\s*(低|中|高)")
MIN_TERM_CHARS = estimation_context.MIN_TERM_CHARS


# ---------- 1. 文章難易度 ----------
def sentence_trace(text: str, embedder, db_url: str) -> dict:
    if SENTENCE_METRIC == "l2":
        out = et.sentence_trace(text, embedder, db_url, top_k=TOP_K)  # main_level_2.estimate_sentence_difficulty と同じ
    else:
        vec = embedder.encode(text)
        conn = psycopg2.connect(db_url)
        try:
            cur = conn.cursor()
            cur.execute("""
                SELECT id, text, difficulty, vector <-> %s::vector AS distance, 1 - (vector <=> %s::vector) AS sim
                FROM sentence_difficulty WHERE vector IS NOT NULL
                ORDER BY vector <=> %s::vector LIMIT %s;
            """, (vec, vec, vec, TOP_K))
            rows = cur.fetchall()
            cur.close()
        finally:
            conn.close()
        neighbors = [{"rank": i, "id": r[0], "text": r[1], "difficulty": r[2], "distance": round(float(r[3]), 4),
                      "similarity": round(float(r[4]), 4)} for i, r in enumerate(rows, start=1)]
        score = sum(n["difficulty"] for n in neighbors) / len(neighbors) if neighbors else 0.0
        out = {"score": score, "top_k": TOP_K, "neighbors": neighbors,
               "formula": (f"({' + '.join(str(n['difficulty']) for n in neighbors)}) / {len(neighbors)} = {score:.2f}"
                           if neighbors else "近い例文なし → 0")}
    out["metric"] = {"l2": "L2 距離（main_level_2 と同じ）", "cosine": "コサイン類似度"}[SENTENCE_METRIC]
    out["method"] = "sentence_difficulty の近い例文 5 件の平均（main_level_2）"
    return out


# ---------- 2a. 一度出てきた語を除いて、専門語彙難易度を計算し直す ----------
def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").lower().replace(" ", "").replace("　", "")


def apply_seen(specialized: dict, user_input: str, history: list | None) -> dict:
    """et.specialized_trace の結果から、一度出てきた語・意味を尋ねている語を除き、残りで計算し直す（新しい dict）。
    除く語がなければ、元の値と同じになる（完全一致 0 語の補正・冪重み平均は main_level_2 と同じ）"""
    users, assistants = estimation_seen.prior_texts(history)
    users_n, assistants_n = [_norm(t) for t in users], [_norm(t) for t in assistants]
    asked = estimation_context.asked_term(user_input)
    asked_n = _norm(asked) if asked else None
    notes = {"seen_user": "それより前の質問文に出てきた語", "seen_assistant": "それより前の応答文に出てきた語",
             "asked": f"意味を尋ねている語（「{asked}」とは）"}
    steps, kept, excluded = [], [], []
    for st in specialized["terms"]:
        st = dict(st)
        raw = st.get("value_before_low_robust", st.get("value"))
        if raw is None:  # 無効な語・SQL エラー：main_level_2 でも計算に入らない
            steps.append(st)
            continue
        term_n = _norm(st.get("clean") or st.get("term"))
        reasons = []
        if raw > 0 and len(term_n) >= MIN_TERM_CHARS:
            if any(term_n in t for t in users_n):
                reasons.append("seen_user")
            if any(term_n in t for t in assistants_n):
                reasons.append("seen_assistant")
            if asked_n and (term_n in asked_n or asked_n in term_n):
                reasons.append("asked")
        if reasons:
            st["context_excluded"] = "+".join(reasons)
            st["context_note"] = "・".join(notes[r] for r in reasons) + " → 平均から除く"
            st["value"] = raw
            excluded.append({"term": st["term"], "value": raw, "reason": st["context_excluded"]})
        else:
            kept.append((st, raw))
        steps.append(st)
    exact_hits = sum(1 for st, _ in kept if st.get("result") == "exact")
    low_robust = exact_hits == 0 and len([v for _, v in kept if v > 0]) <= 1
    vals = []
    for st, raw in kept:
        st.pop("value_before_low_robust", None)
        if low_robust and raw != 0:
            st["value_before_low_robust"] = raw
        st["value"] = 0 if low_robust else raw
        vals.append(st["value"])
    w = et._level_weight
    wsum = sum(w(v) for v in vals)
    avg = 0.0 if wsum == 0.0 else round(float(sum(v * w(v) for v in vals) / wsum), 2)
    formula = (f"Σ(値×重み) / Σ重み = ({' + '.join(f'{v:g}×{w(v):.3f}' for v in vals)}) / "
               f"({' + '.join(f'{w(v):.3f}' for v in vals)}) = {avg:.2f}") if vals else "計算に入る語なし → 0"
    if excluded:
        formula += "（一度出てきた語・意味を尋ねている語として除いた語：" + "、".join(f"{e['term']}（{e['value']:g}）" for e in excluded) + "）"
    out = dict(specialized, score=avg, terms=steps, exact_hits=exact_hits, low_robust_applied=low_robust, formula=formula,
               mean_terms=[{"value": v, "weight": round(w(v), 4)} for v in vals])
    out["context"] = {"version": f"{ML2_VERSION}+{estimation_seen.SEEN_VERSION}", "mode": "seen",
                      "history_available": history is not None, "prior_user_turns": len(users),
                      "prior_assistant_turns": len(assistants), "asked_term": asked, "excluded": excluded,
                      "score_without_context": specialized["score"]}
    return out


# ---------- 3. 統合（LLM による 3 段階の分類） ----------
def classify(llm, prompt: str) -> tuple[str, str, dict]:
    """（理解度, LLM の出力, 記録）。main_level_2 と同じく llm.generate_state(分類プロンプト)。読み取れなければ「中」"""
    info = {"llm_called": True}
    try:
        raw = llm.generate_state(prompt).strip()
    except Exception as e:  # noqa: BLE001
        info["error_first"] = f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(2)
        try:
            raw = llm.generate_state(prompt).strip()
        except Exception as e2:  # noqa: BLE001
            info["error"] = f"{type(e2).__name__}: {str(e2)[:200]}"
            raw = ""
    m = CLASSIFY_RE.search(raw or "")
    info["parsed"] = bool(m)
    return (m.group(1) if m else "中"), raw, info


def classify_rule(sentence: float, vocab: float) -> tuple[str, str, dict]:
    """main_level_2 の分類プロンプトの基準を、LLM ではなく計算で当てはめる（2026-12-02c。model_server_v12 が使う）
    プロンプトの箇条書きの基準：低 = 文章 ≤ 1.5 かつ 専門語彙 0〜1／高 = 文章 > 2.4 または 専門語彙 ≥ 2／それ以外 = 中
    プロンプトにはもう一つ「6:4 の加重平均で 0〜1 低・1〜2 中・2〜3 高」もあり、2 つは食い違うことがある（LLM はその間でぶれていた）。
    箇条書きの基準を使い、加重平均の結果は参考として記録する"""
    ref = et.rule_reference(sentence, vocab)
    level = ref["threshold_rule"]
    return level, f"rule: {level}", {"llm_called": False, "parsed": True, "rule": ref["threshold_detail"]}


# ---------- 11/9 に作り直した辞書と例文（2026-12-02c。model_server_v12 が使う） ----------
# 方式（近い例文 5 件の平均・辞書との照合・減衰・一般語・完全一致 0 語の補正・冪重み平均）は main_level_2 と同じで、照らすデータだけを替える
#   辞書：Test_system/difficulty_v2/new_technical_terms.json（4,035 語、難易度 0〜3。20261109_difficulty_rebuild で作ったものと同じファイル）
#   例文：data/sentence_examples_v2.json（341 文、難易度 1〜3。20261109_difficulty_rebuild/out/new_sentence_examples.json の写し）
#         埋め込みは初回にこのフォルダの data/sentence_examples_v2_emb.npy に作って使い回す（PLaMo、約 2〜3 分）
DICT_V2_DIR = os.path.join(TS, "difficulty_v2")
EXAMPLES_V2 = os.path.join(HERE, "data", "sentence_examples_v2.json")
EXAMPLES_V2_EMB = os.path.join(HERE, "data", "sentence_examples_v2_emb.npy")


class _VecIndex:
    """埋め込みの近い順（pgvector の <-> と同じ L2 距離、または cosine）。値はコサイン類似度も返す"""

    def __init__(self, emb):
        import numpy as np
        self.np = np
        self.E = np.asarray(emb, dtype=np.float64)
        self.sq = (self.E ** 2).sum(axis=1)
        self.norm = np.sqrt(self.sq)

    def nearest(self, vec, k: int, metric: str = "l2"):
        np = self.np
        v = np.asarray(vec, dtype=np.float64)
        dot = self.E @ v
        cos = dot / (self.norm * np.linalg.norm(v))
        if metric == "l2":
            d2 = self.sq - 2 * dot + (v ** 2).sum()
            idx = np.argsort(d2)[:k]
            dist = np.sqrt(np.maximum(d2[idx], 0))
        else:
            idx = np.argsort(-cos)[:k]
            dist = np.sqrt(np.maximum(self.sq[idx] - 2 * dot[idx] + (v ** 2).sum(), 0))
        return [(int(i), float(dd), float(cos[i])) for i, dd in zip(idx, dist)]


class DataV2:
    def __init__(self, embedder):
        import json

        import numpy as np
        with open(os.path.join(DICT_V2_DIR, "new_technical_terms.json"), encoding="utf-8") as f:
            self.terms = json.load(f)
        self.term_level = {t["term"]: int(t["level"]) for t in self.terms}
        self.term_index = _VecIndex(np.load(os.path.join(DICT_V2_DIR, "new_technical_terms_emb.npy")))
        with open(EXAMPLES_V2, encoding="utf-8") as f:
            self.examples = json.load(f)
        if os.path.exists(EXAMPLES_V2_EMB):
            emb = np.load(EXAMPLES_V2_EMB)
        else:
            emb = np.array([embedder.encode(x["text"]) for x in self.examples], dtype=np.float32)
            np.save(EXAMPLES_V2_EMB, emb)
        assert len(emb) == len(self.examples), "例文と埋め込みの数が合いません（data/sentence_examples_v2_emb.npy を消して作り直す）"
        self.example_index = _VecIndex(emb)


def sentence_trace_v2(text: str, embedder, data: DataV2) -> dict:
    """main_level_2.estimate_sentence_difficulty と同じ計算（近い例文 5 件の難易度の平均）を、新しい例文で行う"""
    vec = embedder.encode(text)
    near = data.example_index.nearest(vec, TOP_K, SENTENCE_METRIC)
    neighbors = [{"rank": r, "id": i, "text": data.examples[i]["text"], "difficulty": int(data.examples[i]["difficulty"]),
                  "distance": round(d, 4), "similarity": round(c, 4)} for r, (i, d, c) in enumerate(near, start=1)]
    score = sum(n["difficulty"] for n in neighbors) / len(neighbors) if neighbors else 0.0
    return {"score": score, "top_k": TOP_K, "neighbors": neighbors,
            "formula": (f"({' + '.join(str(n['difficulty']) for n in neighbors)}) / {len(neighbors)} = {score:.2f}"
                        if neighbors else "近い例文なし → 0"),
            "metric": {"l2": "L2 距離（main_level_2 と同じ）", "cosine": "コサイン類似度"}[SENTENCE_METRIC],
            "method": "新しい例文（341 文）の近い 5 件の平均（main_level_2 と同じ計算）"}


def specialized_trace_v2(terms: list[str], embedder, data: DataV2) -> dict:
    """estimation_trace.specialized_trace（= specialized_utils.get_specialized_difficulty_for_terms）と同じ手順を、新しい辞書で行う。
    新しい辞書には一般語（難易度 0）が入っているので、近い語の難易度が 0 のときは 0 にする（減衰の式 1 + (0 − 1) × 類似度 を使わない）"""
    steps, adopted, exact_hits = [], [], 0
    conn = psycopg2.connect(su.PGVECTOR_CONNECTION_STRING)  # 一般語の判定（vocab_difficulty）は main_level_2 と同じ表
    cur = conn.cursor()
    try:
        for t in terms:
            t_clean = re.sub(r"[^\wぁ-んァ-ン一-龥ー・]", "", t)
            t_clean = unicodedata.normalize("NFKC", t_clean).strip()
            step = {"term": t, "clean": t_clean}
            steps.append(step)
            if not t_clean:
                step.update(result="skip_invalid", value=None, note="空または無効な文字のみ → 計算に入れない")
                continue
            if t_clean in data.term_level:
                v = data.term_level[t_clean]
                adopted.append(v)
                exact_hits += 1
                step.update(result="exact", matched=t_clean, freq_level=v, value=v, note=f"新しい辞書に完全一致（難易度 {v}）→ {v}")
                continue
            i, _, sim = data.term_index.nearest(embedder.encode(t_clean), 1, "l2")[0]
            near = data.terms[i]["term"]
            L = int(data.terms[i]["level"])
            step.update(matched=near, similarity=round(sim, 4), freq_level=L)
            general_level = None
            try:
                cur.execute("SELECT difficulty FROM public.vocab_difficulty WHERE lemma = %s LIMIT 1", (near,))
                vr = cur.fetchone()
                if vr and vr[0] is not None:
                    general_level = int(vr[0])
            except Exception:  # noqa: BLE001
                conn.rollback()
            step["general_vocab_level"] = general_level
            if general_level is not None and general_level <= et.GENERAL_MAX:
                adopted.append(0)
                step.update(result="general", value=0, note=f"近い語「{near}」は一般語（一般語彙の難易度 {general_level} ≤ {et.GENERAL_MAX}）→ 0")
            elif sim < et.COS_MIN:
                adopted.append(0)
                step.update(result="low_similarity", value=0, note=f"近い語「{near}」との類似度 {sim:.2f} < {et.COS_MIN} → 0")
            elif L == 0:
                adopted.append(0)
                step.update(result="general", value=0, note=f"近い語「{near}」は新しい辞書で一般語（難易度 0）→ 0")
            else:
                dyn = round(1.0 + (L - 1.0) * (sim ** et.DECAY_GAMMA), 2)
                adopted.append(dyn)
                step.update(result="similar", value=dyn,
                            note=f"近い語「{near}」（難易度 {L}）、類似度 {sim:.3f} → 1 + ({L} − 1) × {sim:.3f} = {dyn:.2f}")
    finally:
        cur.close()
        conn.close()
    nonzero = [d for d in adopted if d > 0]
    low_robust = exact_hits == 0 and len(nonzero) <= 1
    if low_robust:
        adopted = [0 for _ in adopted]
        for s in steps:
            if s.get("value") not in (None, 0):
                s["value_before_low_robust"] = s["value"]
                s["value"] = 0
    w = et._level_weight
    wsum = sum(w(d) for d in adopted)
    avg = 0.0 if wsum == 0.0 else round(float(sum(d * w(d) for d in adopted) / wsum), 2)
    formula = (f"Σ(値×重み) / Σ重み = ({' + '.join(f'{d:g}×{w(d):.3f}' for d in adopted)}) / "
               f"({' + '.join(f'{w(d):.3f}' for d in adopted)}) = {avg:.2f}") if adopted else "計算に入る語なし → 0"
    return {"score": avg, "terms": steps, "exact_hits": exact_hits, "low_robust_applied": low_robust,
            "mean_terms": [{"value": d, "weight": round(w(d), 4)} for d in adopted],
            "weight_formula": f"重み = (値 + 1) ^ {et.WEIGHT_GAMMA}", "formula": formula,
            "dictionary": "difficulty_v2/new_technical_terms.json（4,035 語）"}


def estimate(user_input: str, history: list | None, *, embedder, db_url: str, llm=None, prompt_fn=None,
             data: DataV2 | None = None, integrate: str = "llm") -> dict:
    """model_server の estimate_comprehension と同じ形を返す。prompt_fn = model_server.difficulty_prompt（main_level_2 の文言）
    data = None：ragdb の sentence_difficulty・technical_terms（main_level_2 と同じデータ。v11）／DataV2：11/9 に作り直した例文・辞書（v12）
    integrate = "llm"：main_level_2 と同じく LLM が分類（v11）／"rule"：分類プロンプトの基準を計算で当てはめる（v12）"""
    t0 = time.perf_counter()
    times = {}
    t = time.perf_counter()
    sentence = sentence_trace(user_input, embedder, db_url) if data is None else sentence_trace_v2(user_input, embedder, data)
    times["sentence"] = round(time.perf_counter() - t, 3)
    t = time.perf_counter()
    extraction = et.term_extraction_trace(user_input)
    specialized_all = (et.specialized_trace(extraction["terms"], embedder) if data is None
                       else specialized_trace_v2(extraction["terms"], embedder, data))
    specialized = apply_seen(specialized_all, user_input, history)
    times["vocab"] = round(time.perf_counter() - t, 3)
    sentence_score, vocab_score = float(sentence["score"]), float(specialized["score"])
    prompt = prompt_fn(sentence_score, vocab_score) if prompt_fn else None
    t = time.perf_counter()
    if integrate == "rule":
        comprehension, raw, cinfo = classify_rule(sentence_score, vocab_score)
    else:
        comprehension, raw, cinfo = classify(llm, prompt)
    times["classification"] = round(time.perf_counter() - t, 3)
    return {
        "comprehension": comprehension, "sentence_score": sentence_score, "vocab_score": vocab_score,
        "specialized_terms": extraction["terms"], "classification_raw": raw,
        "trace": {
            "version": f"{et.TRACE_VERSION}+{ML2_VERSION}" + ("+data_v2" if data is not None else "") + f"+{integrate}",
            "method": "main_level_2" if data is None and integrate == "llm" else "main_level_2(data_v2, rule)",
            "input": user_input, "sentence": sentence, "extraction": extraction, "specialized": specialized,
            "classification": {"prompt": prompt if integrate == "llm" else None, "raw": raw, "result": comprehension, **cinfo,
                               "reference": et.rule_reference(sentence_score, vocab_score)},
            "times_sec": times, "duration_sec": round(time.perf_counter() - t0, 2),
        },
    }
