# openwebui_client.py
import os
import requests
import time
import json
from dotenv import load_dotenv
load_dotenv()

class OpenWebUIClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None):
        # ★ここで毎回 getenv する（import時固定をやめる）
        env_base = os.getenv("LOCAL_LLM_BASE_URL", "").rstrip("/")
        env_key = os.getenv("LOCAL_LLM_API_KEY")

        self.base_url = (base_url or env_base).rstrip("/")
        if not self.base_url:
            raise RuntimeError("LOCAL_LLM_BASE_URL is empty. .env is not loaded or missing.")

        self.api_key = api_key or env_key


        print(f"[LLM] POST {self.base_url}/chat/completions")
        print(f"[LLM] POST {self.base_url}")

    def _call(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
        reasoning_effort: str,
    ) -> dict:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,  # gpt-oss系のCoTを短く抑える
            "stream": False,   # ★ 念のため明示
        }

        t0 = time.perf_counter()
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        elapsed = time.perf_counter() - t0
        print(f"[TIME] LLM({model}) API call: {elapsed:.3f} sec")

        if resp.status_code >= 400:
            print("\n=== OpenWebUI HTTP ERROR ===")
            print("URL:", url)
            print("Status:", resp.status_code)
            print("Response text:", resp.text)  # ←サーバの理由がここに出る
            print("Request payload:", json.dumps(payload, ensure_ascii=False, indent=2))
            print("===========================\n")

        resp.raise_for_status()
        data = resp.json()
        if data is None:
            raise RuntimeError("LLM API returned null response")

        # OpenAI互換のエラー
        if "error" in data:
            raise RuntimeError(f"LLM API error: {data['error']}")

        return data

    def chat_completion(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.4,
        reasoning_effort: str = "low",
    ) -> str:
        data = self._call(model, messages, max_tokens, temperature, reasoning_effort)
        choice0 = (data.get("choices") or [{}])[0]
        msg = choice0.get("message") or {}
        finish_reason = choice0.get("finish_reason")

        # 最終回答(content)のみを採用する。reasoning_content(CoT)は
        # ユーザー向け出力に絶対に混ぜない。
        content = msg.get("content")
        if not isinstance(content, str):
            content = None

        if content and content.strip():
            return content.strip()

        # contentが空 = 多くの場合reasoningでmax_tokensを使い切って
        # 最終回答まで到達できなかったケース。reasoning_contentを
        # そのまま流用せず、トークン予算を増やして1回だけ再試行する。
        if finish_reason == "length" or not content:
            print(
                f"⚠️ LLM content is empty (finish_reason={finish_reason}). "
                f"Retrying once with larger max_tokens and minimal reasoning."
            )
            retry_max_tokens = max(max_tokens * 2, max_tokens + 512)
            data = self._call(model, messages, retry_max_tokens, temperature, "low")
            choice0 = (data.get("choices") or [{}])[0]
            msg = choice0.get("message") or {}
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()

        print("⚠️ LLM returned empty content after retry. Returning empty string.")
        return ""
