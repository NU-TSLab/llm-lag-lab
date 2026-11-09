# ▶️ model_server.py
# - 実験用モデルサーバー（main_query_server_ver3.py の処理を流用した新規ファイル）
# - 既存ファイルは import して使うだけで、一切変更しない
# - 理解度推定は main_level_2.py と同じ方法（文章難易度 ＋ 専門語彙難易度 → LLM が低/中/高に分類）
# - condition = "with"    : 理解度推定あり（推定 → 応答スタイル制御）
# - condition = "without" : 推定は行って記録するが、応答には反映しない

import hashlib
import json
import os
import re
import sys
import threading
import time

PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
THIS_FILE = os.path.abspath(__file__)

# 既存モジュールは templates/ や custom_dictionary.csv を相対パスで読むため、
# ver3 を LLM_Main で起動したときと同じ作業ディレクトリに合わせる
os.chdir(PARENT_DIR)
sys.path.insert(0, PARENT_DIR)

from dotenv import load_dotenv  # noqa: E402

# シェル（~/.bashrc など）の LOCAL_LLM_* より .env を優先し、起動環境で接続先が変わらないようにする
load_dotenv(os.path.join(PARENT_DIR, ".env"), override=True)

from flask import Flask, jsonify, request  # noqa: E402
import psycopg2  # noqa: E402

from embedding_utils import PlamoEmbedder  # noqa: E402
from gpt_state_generator_oss import GPTStateLLM  # noqa: E402
from prompter import Prompter  # noqa: E402
from openwebui_client import OpenWebUIClient  # noqa: E402
import spacy  # noqa: E402
import estimation_trace  # noqa: E402  （推定の過程の記録。Test_system/estimation_trace.py）

# specialized_utils.extract_named_entities は呼び出しのたびに spacy.load("ja_ginza") を行う。
# 結果は同じまま毎回の読み込み（数秒）を省くため、読み込んだモデルを使い回す
_spacy_load = spacy.load
_spacy_models = {}


def _cached_spacy_load(name, *args, **kwargs):
    if args or kwargs:
        return _spacy_load(name, *args, **kwargs)
    if name not in _spacy_models:
        _spacy_models[name] = _spacy_load(name)
    return _spacy_models[name]


spacy.load = _cached_spacy_load

sys.path.insert(0, os.path.dirname(THIS_FILE))
import prompts  # noqa: E402  （実験用の応答プロンプト。Test_system/prompts.py）
import estimation_v2  # noqa: E402  （新しい理解度推定：jReadability ＋ 新しい専門用語辞書。Test_system/estimation_v2.py）
import rag_eval  # noqa: E402  （RAGChecker による評価。Test_system/rag_eval.py）
import turn_analysis  # noqa: E402  （対話の分析：発話の種類・応答の難しさ。Test_system/turn_analysis.py）

app = Flask(__name__)

MODEL_CONFIG_PATH = os.path.join(os.path.dirname(THIS_FILE), "model_config.json")
with open(MODEL_CONFIG_PATH, encoding="utf-8") as _f:
    MODEL_CONFIG = json.load(_f)

LLM_MODEL = MODEL_CONFIG["llm_model"]
# 検索・書き換え・応答プロンプトの版（model_config.json の pipelines）。EXP_PIPELINE_VERSION で一時的に上書きできる
# （版どうしを比べる確認用。上書きしたことは /info とスナップショットに残る）
PIPELINE_VERSION = os.getenv("EXP_PIPELINE_VERSION") or MODEL_CONFIG["pipeline_version"]
PIPELINE = MODEL_CONFIG["pipelines"][PIPELINE_VERSION]
SIMILARITY_THRESHOLD = float(PIPELINE["similarity_threshold"])
MAX_RESULTS = int(PIPELINE["max_results"])
NEIGHBOR_CHUNKS = int(PIPELINE.get("neighbor_chunks", 0))
SEARCH_PDF_NAMES = PIPELINE.get("search_pdf_names")  # None = 全論文
PROMPT_KEY = PIPELINE["prompt"]
HISTORY_TURNS = int(MODEL_CONFIG["history_turns"])
_BASE_CONN = os.environ["PGVECTOR_CONNECTION_STRING"].rsplit("/", 1)[0]
RAG_DB_URL = f"{_BASE_CONN}/{MODEL_CONFIG['rag_db']}"
DIFFICULTY_DB_URL = f"{_BASE_CONN}/{MODEL_CONFIG['difficulty_db']}"

# 理解度推定の方法（model_config.json の estimation_method。EXP_ESTIMATION_METHOD で一時的に上書きできる）
#   v2_jreadability_newdict = 2026-11-09 の新方式（estimation_v2.py）、main_level_2 = 前の方式（estimation_trace.py）
ESTIMATION_METHOD = os.getenv("EXP_ESTIMATION_METHOD") or MODEL_CONFIG.get("estimation_method", "main_level_2")
assert ESTIMATION_METHOD in ("main_level_2", estimation_v2.METHOD), ESTIMATION_METHOD


def difficulty_prompt(sentence_score: float, specialized: float) -> str:
    """main_level_2.py の理解度分類プロンプト（文言はそのまま）"""
    difficulty_info = (
        f"文章難易度スコア（1〜3で高いほど難しい）: {sentence_score:.2f}\n"
        f"専門語彙難易度（該当なしは0 / 1〜3で高いほど難しい）: {specialized}\n"
    )
    return (
        f"{difficulty_info}\n\n"
        "以下のスコアは「ユーザーが入力した文章や用語の難しさ」を表しています。\n"
        "文章難易度スコアと専門語彙難易度だけを用いて、ユーザーの理解度を推定してください。\n"
        "\n"
        "・理解度: 低 → 文章難易度スコアが 1.5 以下 かつ 専門語彙難易度 = 0以上1以下\n"
        "            易しい表現のみを用いていると考えられる場合。\n"
        "・理解度: 高 → 文章難易度スコアが 2.4 より大きい、 または専門かつ語彙難易度が 2 以上\n"
        "            難しい文や専門用語を多く用いていると考えられる場合。\n"
        "・理解度: 中 → 上記「低」「高」に当てはまらない中間的なケース。\n"
        "\n"
        "文章難易度と専門語彙難易度は6:4で加重平均し、0~1なら低、1~2なら中、2~3なら高"
        "文章難易度スコアを専門語彙難易度よりやや重めに考慮しつつ、総合的に判断してください。\n"
        "出力は「理解度: 低/中/高」の1行のみ。"
    )

# 状態要約の指示。「なし」条件では理解度を推定させない
STATE_INSTRUCTION = {
    "with": "以下の対話履歴と現在の発話から、ユーザーの目的、関心、理解度などを自然言語で簡潔に要約してください。",
    "without": "以下の対話履歴と現在の発話から、ユーザーの目的と関心を自然言語で簡潔に要約してください。",
}

CLARIFY_TEMPLATE = (
    "直前までの対話内容:\n{summary}\n\n"
    "現在のユーザーの質問:\n「{query}」\n\n"
    "この質問が曖昧な場合、内容が明確になるように具体的に書き換えてください。\n"
    "明確な質問を1文だけ出力してください。"
)

embedder = PlamoEmbedder()
gen_client = OpenWebUIClient()  # 応答生成（プロンプトは prompts.py）
llm = GPTStateLLM(model_name=LLM_MODEL, max_tokens=256)
prompter = Prompter("ldst_custom")
# 新方式の専門語彙（辞書・埋め込み・BCCWJ を起動時に一度だけ読み込む）
vocab_v2 = estimation_v2.VocabScorer(embedder) if ESTIMATION_METHOD == estimation_v2.METHOD else None

# 埋め込みモデル・LLM呼び出しを同時実行させない（複数参加者のリクエストは順番に処理）
_lock = threading.Lock()


def _sha256(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return "missing"


def server_info() -> dict:
    """再現性のために、応答に影響する設定とソースのハッシュを返す"""
    deps = [
        "embedding_utils.py", "db_utils.py", "gpt_state_generator_oss.py", "prompter.py",
        "specialized_utils.py", "openwebui_client.py", "main_level_2.py",
        "templates/ldst_custom.json",
    ]
    return {
        "server": "Test_system/model_server.py",
        "llm_model": LLM_MODEL,
        "llm_base_url": os.getenv("LOCAL_LLM_BASE_URL", ""),
        "rag_db": MODEL_CONFIG["rag_db"],
        "difficulty_db": MODEL_CONFIG["difficulty_db"],
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_overridden_by_env": bool(os.getenv("EXP_PIPELINE_VERSION")),
        "pipeline": PIPELINE,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "max_results": MAX_RESULTS,
        "history_turns": HISTORY_TURNS,
        "prompt_version": prompts.prompt_version(PROMPT_KEY),
        "generation": {"temperature": prompts.GEN_TEMPERATURE, "retry_temperature": prompts.RETRY_TEMPERATURE,
                       "max_tokens": prompts.MAX_TOKENS, "history_turns": prompts.HISTORY_TURNS},
        "estimation_method": ESTIMATION_METHOD,
        "estimation_method_overridden_by_env": bool(os.getenv("EXP_ESTIMATION_METHOD")),
        "source_hashes": {"model_server.py": _sha256(THIS_FILE), "model_config.json": _sha256(MODEL_CONFIG_PATH),
                          "prompts.py": _sha256(os.path.join(os.path.dirname(THIS_FILE), "prompts.py")),
                          "rag_eval.py": _sha256(os.path.join(os.path.dirname(THIS_FILE), "rag_eval.py")),
                          "estimation_trace.py": _sha256(os.path.join(os.path.dirname(THIS_FILE), "estimation_trace.py")),
                          "estimation_v2.py": _sha256(os.path.join(os.path.dirname(THIS_FILE), "estimation_v2.py")),
                          "difficulty_v2/new_technical_terms.json": _sha256(os.path.join(os.path.dirname(THIS_FILE), "difficulty_v2", "new_technical_terms.json")),
                          "turn_analysis.py": _sha256(os.path.join(os.path.dirname(THIS_FILE), "turn_analysis.py")),
                          **{d: _sha256(d) for d in deps}},
    }


def search_similar(embedding: list[float], top_k: int, pdf_names: list[str] | None = None) -> list[tuple[str, float, dict]]:
    """documents.metadata_id → metadata の構成に合わせたベクトル検索（コサイン類似度の降順）。
    db_utils.search_similar は documents.pdf_name 列を前提としており、現在の DB では使えないため置き換える。
    meta には doc_id（チャンクの id）と metadata_id（論文の id）も入れる（RAGChecker の評価で本文を引くため）。
    pdf_names を渡すと、その論文だけを検索する"""
    vec = str(list(embedding))
    where = "WHERE m.pdf_name = ANY(%s)" if pdf_names else ""
    args = (vec, *((list(pdf_names),) if pdf_names else ()), vec, top_k)
    conn = psycopg2.connect(RAG_DB_URL)
    try:
        cur = conn.cursor()
        cur.execute(f"""
            SELECT d.content, 1 - (d.embedding <=> %s::vector) AS similarity,
                   m.title, m.author, m.affiliation, m.publication_date, m.pdf_name, d.id, d.metadata_id
            FROM documents d LEFT JOIN metadata m ON d.metadata_id = m.id
            {where}
            ORDER BY d.embedding <=> %s::vector
            LIMIT %s;
        """, args)
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()
    keys = ("title", "author", "affiliation", "publication_date", "pdf_name", "doc_id", "metadata_id")
    return [(r[0], float(r[1]), dict(zip(keys, r[2:]))) for r in rows]


def estimate_comprehension(user_input: str) -> dict:
    """main_level_2.py と同じ推定を行い、過程（近い例文・語ごとの判定・式・分類プロンプトと出力）も返す。
    呼び出し側で _lock を取ること（埋め込みモデルを共有するため）"""
    t0 = time.perf_counter()
    if ESTIMATION_METHOD == estimation_v2.METHOD:
        # 新方式：文章難易度 = jReadability（初級 1・中級 2・上級 3）、専門語彙 = 新しい辞書（estimation_v2.py）
        sentence = estimation_v2.sentence_trace(user_input)
        extraction, specialized = vocab_v2.trace(user_input)
        trace_version = estimation_v2.TRACE_VERSION
    else:
        sentence = estimation_trace.sentence_trace(user_input, embedder, DIFFICULTY_DB_URL)
        extraction = estimation_trace.term_extraction_trace(user_input)
        specialized = estimation_trace.specialized_trace(extraction["terms"], embedder)
        trace_version = estimation_trace.TRACE_VERSION
    sentence_score, vocab_score = float(sentence["score"]), float(specialized["score"])
    prompt = difficulty_prompt(sentence_score, vocab_score)
    comprehension, raw = classify_comprehension(sentence_score, vocab_score)
    return {
        "comprehension": comprehension, "sentence_score": sentence_score, "vocab_score": vocab_score,
        "specialized_terms": extraction["terms"], "classification_raw": raw,
        "trace": {
            "version": trace_version, "method": ESTIMATION_METHOD, "input": user_input,
            "sentence": sentence, "extraction": extraction, "specialized": specialized,
            "classification": {"prompt": prompt, "raw": raw, "result": comprehension,
                               "parsed": bool(re.search(r"理解度\s*[:]?\s*(低|中|高)", raw)),  # False = 読み取れず「中」にした
                               "reference": estimation_trace.rule_reference(sentence_score, vocab_score)},
            "duration_sec": round(time.perf_counter() - t0, 2),
        },
    }


def classify_comprehension(sentence: float, specialized: float) -> tuple[str, str]:
    """main_level_2.py と同じく LLM に分類させる。読み取れなければ「中」。（判定, LLM の出力）"""
    raw = llm.generate_state(difficulty_prompt(sentence, specialized)).strip()
    m = re.search(r"理解度\s*[:]?\s*(低|中|高)", raw)
    return (m.group(1) if m else "中"), raw


def format_history(history: list) -> str:
    lines = []
    for turn in history[-HISTORY_TURNS:]:
        if turn.get("role") == "user":
            lines.append(f"ユーザー: {turn.get('content', '')}")
        elif turn.get("role") == "assistant":
            lines.append(f"アシスタント: {turn.get('content', '')}")
    return "\n".join(lines) + "\n" if lines else ""


# ---------- v2：質問の書き換えを必要なときだけ行う ----------
# 書き換えが必要かのルール：前に会話があり、指示語を含むか、短くて省略がありそうな質問
DEMONSTRATIVE = re.compile(r"(それ|これ|あれ|そこ|ここ|その|この|あの|さっき|先ほど|前の|上の|今の|そういう|こういう|"
                           r"そのような|このような|前者|後者|どっち|どちら)")
SHORT_QUERY_CHARS = 12

COREF_TEMPLATE = (
    "直前の会話:\n{history}\n\n"
    "現在の質問:\n「{query}」\n\n"
    "現在の質問に含まれる指示語（「それ」「その手法」など）や省略された言葉を、直前の会話に出てきた言葉で置き換えて、"
    "それだけで意味が通じる質問に書き直してください。\n"
    "規則:\n"
    "- 置き換えと補いだけを行い、質問の内容や範囲は変えないでください。\n"
    "- 直前の会話にない情報・例・観点を付け足してはいけません。\n"
    "- 書き直す必要がなければ、現在の質問をそのまま出力してください。\n"
    "出力は書き直した質問1文だけにしてください。"
)
EXPAND_TEMPLATE = (
    "次の質問を、交通信号の制御に関する研究論文を検索するために言い換えてください。\n"
    "質問:\n「{query}」\n\n"
    "規則:\n"
    "- 日常の言葉で書かれた部分に、論文で使われる専門用語を補ってください。\n"
    "- 質問の意味や範囲は変えず、質問にない内容・例・観点を付け足してはいけません。\n"
    "- 補う用語がなければ、質問をそのまま出力してください。\n"
    "出力は言い換えた質問1文だけにしてください。"
)


def _nouns(text: str) -> set[str]:
    """名詞・固有名詞（2文字以上）。書き換えで新しく足された語を数えるのに使う"""
    nlp = spacy.load("ja_ginza")
    return {t.text for t in nlp(text) if t.pos_ in {"NOUN", "PROPN"} and len(t.text) >= 2}


def _new_terms(rewritten: str, base: str) -> list[str]:
    """書き換えた文の名詞のうち、元の文（と直前の会話）に出てこない語"""
    return sorted(n for n in _nouns(rewritten) if n not in base)


def _clean_one_line(text: str) -> str:
    t = (text or "").strip().strip("「」\"'")
    return t.splitlines()[0].strip() if t else ""


def _recent_dialogue(history: list, turns: int = 4, max_chars: int = 300) -> str:
    """書き換えに渡す直前の会話（今回の質問を除く）。長い応答は先頭だけにする"""
    lines = []
    for t in [t for t in history[:-1] if t.get("role") in ("user", "assistant")][-turns:]:
        who = "ユーザー" if t["role"] == "user" else "アシスタント"
        lines.append(f"{who}: {(t.get('content') or '').strip()[:max_chars]}")
    return "\n".join(lines)


def _merge_candidates(found: dict, candidates: list, source: str):
    """同じチャンクが複数の検索で見つかったら、類似度の高い方を残す"""
    for c, sim, m in candidates:
        cur = found.get(m["doc_id"])
        if cur is None or sim > cur[1]:
            found[m["doc_id"]] = (c, sim, {**m, "query": source})


def process_query_v2(history: list, user_input: str) -> dict:
    """検索に使う質問を決めて検索する。
    1. 前に会話があり、指示語・省略がある場合だけ、直前の会話の言葉で補う（内容を足した書き換えは捨てる）
    2. まず（補った）質問のまま検索し、最も近い資料の類似度が expand_below_similarity 未満のときだけ、
       専門用語を補った質問でも検索して結果を合わせる
    応答の補足（［質問の意図］）に渡すのは 1 で補った質問だけ。2 の言い換えは検索にだけ使う"""
    info = {"version": "v2", "coref": None, "expand": None, "search_queries": []}
    query = user_input
    has_prior = any(t.get("role") == "user" for t in history[:-1])
    if not has_prior:
        reason = "最初の質問"
    elif DEMONSTRATIVE.search(user_input):
        reason = "指示語あり"
    elif len(user_input) <= SHORT_QUERY_CHARS:
        reason = "短い質問（省略の可能性）"
    else:
        reason = None
    if reason in ("指示語あり", "短い質問（省略の可能性）"):
        dialogue = _recent_dialogue(history)
        out = _clean_one_line(llm.generate_state(COREF_TEMPLATE.format(history=dialogue, query=user_input)))
        added = _new_terms(out, user_input + dialogue) if out else []
        ok = bool(out) and len(added) <= int(PIPELINE["max_new_terms_coref"])
        info["coref"] = {"reason": reason, "output": out, "new_terms": added, "accepted": ok}
        if ok:
            query = out
    else:
        info["coref"] = {"reason": reason or "指示語・省略なし", "accepted": False, "skipped": True}

    found = {}
    _merge_candidates(found, search_similar(embedder.encode(query), MAX_RESULTS, SEARCH_PDF_NAMES),
                      "coref" if query != user_input else "original")
    info["search_queries"].append(query)
    top = max((v[1] for v in found.values()), default=0.0)
    if top < float(PIPELINE["expand_below_similarity"]):
        out = _clean_one_line(llm.generate_state(EXPAND_TEMPLATE.format(query=query)))
        added = _new_terms(out, query) if out else []
        ok = bool(out) and out != query and len(added) <= int(PIPELINE["max_new_terms_expand"])
        info["expand"] = {"reason": f"最も近い資料の類似度 {top:.3f} < {PIPELINE['expand_below_similarity']}",
                          "output": out, "new_terms": added, "accepted": ok}
        if ok:
            _merge_candidates(found, search_similar(embedder.encode(out), MAX_RESULTS, SEARCH_PDF_NAMES), "expanded")
            info["search_queries"].append(out)
    else:
        info["expand"] = {"reason": f"最も近い資料の類似度 {top:.3f} ≥ {PIPELINE['expand_below_similarity']}",
                          "accepted": False, "skipped": True}
    candidates = sorted(found.values(), key=lambda x: -x[1])[:MAX_RESULTS]
    return {"clarified_query": query, "hint": query if query != user_input else None,
            "candidates": candidates, "info": info}


def neighbor_chunks(hits: list, n: int) -> list[tuple[str, dict]]:
    """使う資料（hits）の前後 n チャンク（同じ論文の中だけ）。論文はチャンクの id 順に保存されている"""
    if n <= 0 or not hits:
        return []
    have = {m["doc_id"] for _, _, m in hits}
    want = {}
    for _, _, m in hits:
        for k in range(1, n + 1):
            for i in (m["doc_id"] - k, m["doc_id"] + k):
                if i not in have:
                    want.setdefault(i, m)
    if not want:
        return []
    rows = _rag_rows("""SELECT d.id, d.content, d.metadata_id, m.title, m.pdf_name FROM documents d
                        LEFT JOIN metadata m ON d.metadata_id = m.id WHERE d.id = ANY(%s)""", (list(want),))
    out = []
    for i, content, mid, title, pdf in rows:
        src = want[i]
        if mid == src["metadata_id"]:
            out.append((content, {"doc_id": i, "metadata_id": mid, "title": title, "pdf_name": pdf,
                                  "neighbor_of": src["doc_id"]}))
    return out


def assemble_context(hits: list, neighbors: list) -> list[tuple[str, str]]:
    """応答に渡す資料。論文ごとにまとめ（類似度の高い論文から）、論文の中は本文の順に並べ、続いたチャンクはつなげる"""
    by_paper = {}
    best = {}
    for c, s, m in hits:
        by_paper.setdefault(m["metadata_id"], {})[m["doc_id"]] = (c, m.get("title") or "")
        best[m["metadata_id"]] = max(best.get(m["metadata_id"], 0), s)
    for c, m in neighbors:
        by_paper.setdefault(m["metadata_id"], {})[m["doc_id"]] = (c, m.get("title") or "")
    blocks = []
    for mid in sorted(by_paper, key=lambda k: -best.get(k, 0)):
        items = sorted(by_paper[mid].items())
        run, prev = [], None
        for i, (c, title) in items:
            if prev is not None and i != prev + 1:
                blocks.append(("\n".join(run), title))
                run = []
            run.append(c.strip())
            prev = i
        blocks.append(("\n".join(run), items[0][1][1]))
    return blocks


def run_query(history: list, condition: str) -> dict:
    timings = {}
    t_all = time.perf_counter()

    user_input = ""
    for turn in reversed(history):
        if turn.get("role") == "user":
            user_input = (turn.get("content") or "").strip()
            break
    if not user_input:
        raise ValueError("ユーザーの発話が見つかりません")

    # 状態要約
    t = time.perf_counter()
    state_prompt = prompter.generate_prompt(
        instruction=STATE_INSTRUCTION[condition],
        # ver3 と同じく、直近履歴（最新発話を含む）の後に現在の発話を付ける
        input=format_history(history) + f"\nユーザー: {user_input}",
    )
    if condition == "without":
        # ldst_custom テンプレートの文言には「理解度」が含まれるため、なし条件では除く
        state_prompt = state_prompt.replace("・理解度", "")
    state_summary = llm.generate_state(state_prompt)
    timings["state_summary"] = time.perf_counter() - t

    # 検索に使う質問。v1 = 毎回 LLM で明確化 / v2 = 必要なときだけ補う（検索も process_query_v2 の中で行う）
    t = time.perf_counter()
    query_processing = None
    if PIPELINE["query_rewrite"] == "always":
        clarified_query = llm.generate_state(
            CLARIFY_TEMPLATE.format(summary=state_summary, query=user_input)
        ).strip()
        hint = clarified_query
    else:
        qp = process_query_v2(history, user_input)
        clarified_query, hint, query_processing = qp["clarified_query"], qp["hint"], qp["info"]
    timings["clarify"] = time.perf_counter() - t

    # 理解度推定：両条件で行う（なし条件は記録のみで、応答には反映しない）
    # 両条件で同じ処理を通すので、応答までの待ち時間も条件間でそろう
    t = time.perf_counter()
    # main_level_2.py と同じ：文章難易度（例文の近傍5件）＋ 専門語彙難易度（GiNZA で抽出した語 → technical_terms）
    est = estimate_comprehension(user_input)
    comprehension, sentence_score, vocab_score = est["comprehension"], est["sentence_score"], est["vocab_score"]
    specialized_terms, classification_raw = est["specialized_terms"], est["classification_raw"]
    timings["comprehension"] = time.perf_counter() - t
    used_in_response = condition == "with"

    # 検索
    t = time.perf_counter()
    if query_processing is None:
        candidates = search_similar(embedder.encode(clarified_query), top_k=MAX_RESULTS, pdf_names=SEARCH_PDF_NAMES)
    else:
        candidates = qp["candidates"]
    results = [(c, s, m) for c, s, m in candidates if s >= SIMILARITY_THRESHOLD]
    neighbors = neighbor_chunks(results, NEIGHBOR_CHUNKS)
    timings["retrieval"] = time.perf_counter() - t

    # 応答生成（prompts.py）：共通プロンプト ＋（推定ありのみ）理解度に応じた難しさの指示。
    # 資料は出典つきで渡し、答えるのは参加者自身の質問。履歴は両条件で同じだけ渡す
    if NEIGHBOR_CHUNKS > 0 or PROMPT_KEY != "v1":
        chunks = assemble_context(results, neighbors)
    else:
        chunks = [(c, m.get("title") or "") for c, _, m in results]
    messages = prompts.build_messages(
        condition, user_input, chunks, hint, history[:-1],
        # なし条件では推定結果を渡さない（共通プロンプトのみ）
        level=comprehension if used_in_response else None,
        state_summary=state_summary if used_in_response else None, version=PROMPT_KEY)
    t = time.perf_counter()
    response = gen_client.chat_completion(model=LLM_MODEL, messages=messages, max_tokens=prompts.MAX_TOKENS,
                                          temperature=prompts.GEN_TEMPERATURE, reasoning_effort="low")
    # 崩れた応答（意味のない繰り返し等）は1回だけ作り直し、そのことを記録する
    degenerate = prompts.degenerate_reason(response)
    regenerated = None
    if degenerate:
        regenerated = degenerate
        response = gen_client.chat_completion(model=LLM_MODEL, messages=messages, max_tokens=prompts.MAX_TOKENS,
                                              temperature=prompts.RETRY_TEMPERATURE, reasoning_effort="low")
        degenerate = prompts.degenerate_reason(response)
    timings["generation"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t_all

    return {
        "condition": condition,
        "response": response,
        "prompt_version": prompts.prompt_version(PROMPT_KEY),
        "pipeline_version": PIPELINE_VERSION,
        "query_processing": query_processing,  # v2：書き換えたか・その理由・検索に使った質問（v1 は None）
        "regenerated": regenerated,          # 作り直した場合、その理由
        "degenerate": degenerate,            # 作り直しても崩れていた場合、その理由
        "ends_with_question": prompts.ends_with_question(response),
        "comprehension_used_in_response": used_in_response,  # False = 記録のみ（応答には反映していない）
        "comprehension": comprehension,
        "estimation_method": ESTIMATION_METHOD,
        "vocab_score": vocab_score,              # 専門語彙難易度（該当なしは 0 / 1〜3）
        "specialized_terms": specialized_terms,  # 専門語彙難易度の対象にした語
        "classification_raw": classification_raw,  # 分類 LLM の出力そのもの
        "sentence_score": sentence_score,
        "estimation_trace": est["trace"],        # 推定の過程（管理者画面で表示）
        "state_summary": state_summary,
        "clarified_query": clarified_query,
        # しきい値未満も含めた候補（解析用）。used = 応答生成に使ったか。
        # kind = neighbor は使う資料の前後から足したチャンク（類似度なし。検索の集計には入れない）
        "retrieved": [
            {"title": m.get("title"), "pdf_name": m.get("pdf_name"), "similarity": round(s, 4),
             "used": s >= SIMILARITY_THRESHOLD, "doc_id": m.get("doc_id"), "metadata_id": m.get("metadata_id"),
             **({"query": m["query"]} if m.get("query") else {})}
            for _, s, m in candidates
        ] + [
            {"title": m.get("title"), "pdf_name": m.get("pdf_name"), "similarity": None, "used": True,
             "kind": "neighbor", "neighbor_of": m["neighbor_of"], "doc_id": m["doc_id"], "metadata_id": m["metadata_id"]}
            for _, m in neighbors
        ],
        "timings_sec": {k: round(v, 3) for k, v in timings.items()},
    }


def _rag_rows(sql: str, args: tuple) -> list:
    conn = psycopg2.connect(RAG_DB_URL)
    try:
        cur = conn.cursor()
        cur.execute(sql, args)
        rows = cur.fetchall()
        cur.close()
        return rows
    finally:
        conn.close()


def reference_papers(queries: list[str]) -> list[dict]:
    """参照回答の根拠にする論文を選ぶ：元の質問・書き換えた質問それぞれで上位 SEARCH_TOP_K チャンクを検索し、
    論文ごとの最高類似度が高い順に REFERENCE_PAPERS 本。論文は全チャンク（本文の順）を渡す"""
    best = {}
    for q in queries:
        if not (q or "").strip():
            continue
        with _lock:
            vec = embedder.encode(q)
        for _, sim, m in search_similar(vec, top_k=rag_eval.SEARCH_TOP_K):
            mid = m.get("metadata_id")
            if mid is not None and sim > best.get(mid, (-1, None))[0]:
                best[mid] = (sim, m.get("title"))
    chosen = sorted(best.items(), key=lambda x: -x[1][0])[:rag_eval.REFERENCE_PAPERS]
    papers = []
    for mid, (sim, title) in chosen:
        chunks = [r[0] for r in _rag_rows("SELECT content FROM documents WHERE metadata_id = %s ORDER BY id", (mid,))]
        papers.append({"metadata_id": mid, "title": title, "max_similarity": round(sim, 4), "chunks": chunks})
    return papers


def used_contexts(retrieved: list | None, clarified_query: str) -> tuple[list[dict], str]:
    """応答の生成に使った資料の本文。チャンクの id が記録されていればそれを使い、
    古い記録（id なし）は書き換えた質問で検索し直して再現する（埋め込み・DB が同じなら同じ結果になる）"""
    used = [r for r in (retrieved or []) if r.get("used")]
    if used and all(r.get("doc_id") is not None for r in used):
        ids = [r["doc_id"] for r in used]
        texts = dict(_rag_rows("SELECT id, content FROM documents WHERE id = ANY(%s)", (ids,)))
        return [{"doc_id": i, "text": texts[i]} for i in ids if i in texts], "logged"
    if retrieved is not None and not used:
        return [], "logged"
    with _lock:
        vec = embedder.encode(clarified_query)
    found = [(c, s, m) for c, s, m in search_similar(vec, top_k=MAX_RESULTS, pdf_names=SEARCH_PDF_NAMES)
             if s >= SIMILARITY_THRESHOLD]
    return [{"doc_id": m["doc_id"], "text": c} for c, _, m in found], "re_searched"


def ragcheck(data: dict) -> dict:
    """1 件の応答を RAGChecker で評価する。参加者の応答処理を止めないよう、埋め込みの計算以外はロックを取らない"""
    t0 = time.perf_counter()
    question = (data.get("question") or "").strip()
    response = (data.get("response") or "").strip()
    clarified = (data.get("clarified_query") or question).strip()
    if not question or not response:
        raise ValueError("question と response が必要です")
    contexts, context_source = used_contexts(data.get("retrieved"), clarified)
    papers = reference_papers([question, clarified])
    gt_answer = rag_eval.llm_call(LLM_MODEL, rag_eval.reference_messages(question, data.get("history") or [], papers),
                                  max_tokens=2000).strip()
    out = {
        "gt_answer": gt_answer,
        "gt_papers": [{k: p[k] for k in ("metadata_id", "title", "max_similarity")} for p in papers],
        "contexts": [{"doc_id": c["doc_id"]} for c in contexts],
        "context_source": context_source,
        "evaluator": rag_eval.evaluator_info(LLM_MODEL),
    }
    if not gt_answer or rag_eval.is_no_answer(gt_answer):
        # 論文に答えがない質問（あいさつなど）は正解と比べられないので、指標は計算しない
        out.update(status="no_reference", metrics={k: None for k in rag_eval.METRICS}, extra_metrics={}, details={})
    else:
        out.update(status="ok", **rag_eval.run_ragchecker(LLM_MODEL, question, gt_answer, response, contexts))
    out["duration_sec"] = round(time.perf_counter() - t0, 2)
    return out


@app.route("/ragcheck", methods=["POST"])
def ragcheck_route():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "リクエスト形式が不正です（dict expected）"}), 400
    try:
        return jsonify(ragcheck(data))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        app.logger.exception("ragcheck failed")
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/analyze_turn", methods=["POST"])
def analyze_turn_route():
    """対話の分析（管理画面から後で実行。応答は作らない）。
    発話の種類は LLM で分類（埋め込みを使わないのでロックは取らない）、応答の難しさは理解度推定と同じ計算（ロックを取る）"""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not (data.get("user_text") or "").strip():
        return jsonify({"error": "user_text が必要です"}), 400
    try:
        raw = rag_eval.llm_call(LLM_MODEL, turn_analysis.turn_type_messages(data["user_text"], data.get("prev_assistant")),
                                max_tokens=600).strip()
        out = {"turn_type": turn_analysis.parse_turn_type(raw), "turn_type_raw": raw,
               "analyzer": {"version": turn_analysis.ANALYSIS_VERSION, "model": LLM_MODEL, "temperature": 0,
                            "estimation_trace_version": estimation_trace.TRACE_VERSION}}
        text = (data.get("assistant_text") or "").strip()
        if text:
            with _lock:
                out["response_difficulty"] = turn_analysis.response_difficulty(text, embedder, DIFFICULTY_DB_URL)
        return jsonify(out)
    except Exception as e:
        app.logger.exception("analyze_turn failed")
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/estimate", methods=["POST"])
def estimate_route():
    """理解度推定だけを行う（応答は作らない）。推定を記録していない過去の発話を、後から推定して記録するために使う"""
    data = request.get_json(silent=True)
    text = (data or {}).get("text", "").strip() if isinstance(data, dict) else ""
    if not text:
        return jsonify({"error": "text が必要です"}), 400
    try:
        with _lock:
            return jsonify(estimate_comprehension(text))
    except Exception as e:
        app.logger.exception("estimate failed")
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/info", methods=["GET"])
def info():
    return jsonify(server_info())


@app.route("/query", methods=["POST"])
def query():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "リクエスト形式が不正です（dict expected）"}), 400
    condition = data.get("condition")
    if condition not in ("with", "without"):
        return jsonify({"error": "condition は 'with' または 'without' を指定してください"}), 400
    history = data.get("history")
    if not isinstance(history, list) or not history:
        return jsonify({"error": "履歴が存在しません"}), 400

    with _lock:
        try:
            result = run_query(history, condition)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:  # 原因の把握のため例外の型と内容を返す
            app.logger.exception("query failed")
            return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
