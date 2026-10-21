# ▶️ rag_eval.py
# - RAGChecker による応答 1 件ごとの評価（model_server.py の /ragcheck から呼ぶ）
# - 自由なチャットには正解の回答がないため、関連する論文の全文から LLM で参照回答（擬似正解）を作り、
#   RAGChecker の gt_answer に使う。参照回答の作り方を変えたら GT_PROMPT_VERSION を上げる
# - 記録する指標（RAGChecker の値。0〜1、Hallucination だけは低いほど良い）
#     faithfulness, hallucination, precision, recall, f1, claim_recall, context_precision
#   ほかに RAGChecker が同時に出す context_utilization / noise_sensitivity / self_knowledge も残す

import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests

GT_PROMPT_VERSION = "gt-2026-10-21a"
NO_ANSWER = "資料に該当する情報はありません"
REFERENCE_PAPERS = 3     # 参照回答の根拠にする論文の数
SEARCH_TOP_K = 20        # 参照論文を選ぶときに見るチャンクの数（元の質問・書き換えた質問それぞれ）
HISTORY_MESSAGES = 6     # 参照回答を作るときに渡す直前の会話（発話の数）
WORKERS = 4              # RAGChecker の LLM 呼び出しの同時実行数

METRICS = ["faithfulness", "hallucination", "precision", "recall", "f1", "claim_recall", "context_precision"]
EXTRA_METRICS = ["context_utilization", "noise_sensitivity_in_relevant", "noise_sensitivity_in_irrelevant",
                 "self_knowledge"]

GT_SYSTEM = f"""あなたは研究論文の内容に基づいて、質問に対する模範解答（評価用の参照回答）を作成します。
次の規則に従って日本語で書いてください。
- ［論文］に書かれていることだけを根拠にしてください。論文にないことを推測や一般知識で補ってはいけません。
- 質問に答えるのに必要な事実を、漏れなく、ただし質問と関係のない内容は含めずに書いてください。
- 一つの文には一つの事実だけを書き、5〜10文程度の普通の文章にしてください。Markdown の記法は使わないでください。
- 質問が直前の会話を指している場合（「それ」「その研究」など）は、［直前の会話］から何を指しているかを判断してください。
- ［論文］に答えが書かれていない場合、またはあいさつなど論文の内容を尋ねていない発話の場合は、
  「{NO_ANSWER}」とだけ出力してください。"""


def _llm_settings():
    base = os.getenv("LOCAL_LLM_BASE_URL", "").rstrip("/")
    if not base:
        raise RuntimeError("LOCAL_LLM_BASE_URL が設定されていません")
    headers = {"Content-Type": "application/json"}
    if os.getenv("LOCAL_LLM_API_KEY"):
        headers["Authorization"] = f"Bearer {os.getenv('LOCAL_LLM_API_KEY')}"
    return base + "/chat/completions", headers


def llm_call(model: str, messages, max_tokens: int = 1400) -> str:
    """評価用の LLM 呼び出し（再現性のため temperature 0）"""
    url, headers = _llm_settings()
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    last = None
    for attempt in range(3):  # 一時的な通信エラーは少し待って再試行する
        try:
            resp = requests.post(url, headers=headers, timeout=300, json={
                "model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                "reasoning_effort": "low", "stream": False})
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"] or ""
        except (requests.RequestException, KeyError, ValueError) as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"LLM の呼び出しに失敗しました: {last}")


def reference_messages(question: str, history: list[dict], papers: list[dict]) -> list[dict]:
    """papers = [{"title": ..., "chunks": [本文, ...]}, ...]"""
    hist = [t for t in history if t.get("role") in ("user", "assistant") and (t.get("content") or "").strip()]
    hist_text = "\n".join(f"{'ユーザー' if t['role'] == 'user' else 'アシスタント'}: {t['content'].strip()}"
                          for t in hist[-HISTORY_MESSAGES:]) or "（なし）"
    docs = "\n\n".join(f"［論文{i}］{p['title'] or '（題名不明）'}\n" + "\n".join(c.strip() for c in p["chunks"])
                       for i, p in enumerate(papers, start=1))
    return [{"role": "system", "content": GT_SYSTEM},
            {"role": "user", "content": f"［論文］\n{docs}\n\n［直前の会話］\n{hist_text}\n\n［質問］\n{question}"}]


def is_no_answer(text: str) -> bool:
    return NO_ANSWER in (text or "") and len(text.strip()) <= len(NO_ANSWER) + 10


def run_ragchecker(model: str, question: str, gt_answer: str, response: str, contexts: list[dict]) -> dict:
    """RAGChecker を 1 件分実行する。contexts = [{"doc_id": ..., "text": ...}]。
    資料を使わなかった応答は検索・根拠に関する指標を計算できないので、正解との比較（precision/recall/f1）だけ出す"""
    from ragchecker import RAGChecker, RAGResults
    from ragchecker.container import RAGResult, RetrievedDoc
    from ragchecker.metrics import all_metrics, overall_metrics

    def api(prompts):
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            return list(pool.map(lambda p: llm_call(model, p), prompts))

    result = RAGResult(query_id="0", query=question, gt_answer=gt_answer, response=response,
                       retrieved_context=[RetrievedDoc(doc_id=str(c["doc_id"]), text=c["text"]) for c in contexts])
    results = RAGResults(results=[result])
    checker = RAGChecker(extractor_name=model, checker_name=model, batch_size_extractor=8, batch_size_checker=8,
                         joint_check=True, joint_check_num=5, custom_llm_api_func=api)
    try:
        checker.evaluate(results, all_metrics if contexts else [overall_metrics])
    except KeyError:
        # 主張が 0 件だと一部の指標が計算されず、全体の集計で KeyError になる（各指標は計算済み）
        pass
    m = result.metrics
    value = lambda k: None if m.get(k) is None else round(float(m[k]), 4)
    return {
        "metrics": {k: value(k) for k in METRICS},
        "extra_metrics": {k: value(k) for k in EXTRA_METRICS},
        "details": {
            "response_claims": result.response_claims, "gt_answer_claims": result.gt_answer_claims,
            "answer2response": result.answer2response, "response2answer": result.response2answer,
            "retrieved2response": result.retrieved2response, "retrieved2answer": result.retrieved2answer,
        },
    }


def evaluator_info(model: str) -> dict:
    try:
        from importlib.metadata import version
        ver = {"ragchecker": version("ragchecker"), "refchecker": version("refchecker")}
    except Exception:
        ver = {}
    return {"model": model, "gt_prompt_version": GT_PROMPT_VERSION, "reference_papers": REFERENCE_PAPERS,
            "search_top_k": SEARCH_TOP_K, "temperature": 0, "joint_check_num": 5, **ver}
