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

    def chat_completion(
        
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.4,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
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
        resp.raise_for_status()
        data = resp.json()

        # OpenAI互換のエラー
        if "error" in data:
            raise RuntimeError(f"LLM API error: {data['error']}")

        # choices[0] を取り出す
        choice0 = (data.get("choices") or [{}])[0]
        msg = choice0.get("message") or {}

        # ★ まず content、ダメなら reasoning_content を拾う
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            content = msg.get("reasoning_content")

        # それでもダメなら保険（環境差対策）
        if not isinstance(content, str) or not content.strip():
            content = choice0.get("text") or (choice0.get("delta") or {}).get("content")

        if not isinstance(content, str) or not content.strip():
            print("⚠️ LLM returned empty content. fallback to empty string.")
            # デバッグしたい時だけ↓を有効に
            # print("RAW RESPONSE:", data)
            return ""

        return content.strip()
