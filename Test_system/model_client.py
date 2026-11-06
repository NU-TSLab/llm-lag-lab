# ▶️ model_client.py
# - 実験アプリからモデルサーバー（model_server.py）を呼び出す

import requests


class ModelError(RuntimeError):
    pass


class ModelClient:
    def __init__(self, base_url: str, timeout_sec: float):
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def query(self, history: list[dict], condition: str) -> dict:
        try:
            resp = requests.post(
                f"{self.base_url}/query",
                json={"history": history, "condition": condition},
                timeout=self.timeout_sec,
            )
        except requests.Timeout as e:
            raise ModelError(f"モデルサーバーが {self.timeout_sec} 秒以内に応答しませんでした") from e
        except requests.RequestException as e:
            raise ModelError(f"モデルサーバーに接続できません: {e}") from e
        try:
            data = resp.json()
        except ValueError:
            raise ModelError(f"モデルサーバーの応答が JSON ではありません (HTTP {resp.status_code})")
        if resp.status_code != 200:
            raise ModelError(f"HTTP {resp.status_code}: {data.get('error', '')}")
        if not isinstance(data.get("response"), str) or not data["response"].strip():
            raise ModelError("モデルサーバーの応答本文が空です")
        return data

    def ragcheck(self, payload: dict, timeout_sec: float = 1200) -> dict:
        """RAGChecker による 1 件の評価（数十秒〜数分かかる）"""
        try:
            resp = requests.post(f"{self.base_url}/ragcheck", json=payload, timeout=timeout_sec)
        except requests.RequestException as e:
            raise ModelError(f"モデルサーバーに接続できません: {e}") from e
        try:
            data = resp.json()
        except ValueError:
            raise ModelError(f"モデルサーバーの応答が JSON ではありません (HTTP {resp.status_code})")
        if resp.status_code != 200:
            raise ModelError(f"HTTP {resp.status_code}: {data.get('error', '')}")
        return data

    def estimate(self, text: str, timeout_sec: float = 300) -> dict:
        """理解度推定だけを行う（過去の発話を後から推定するため）"""
        try:
            resp = requests.post(f"{self.base_url}/estimate", json={"text": text}, timeout=timeout_sec)
        except requests.RequestException as e:
            raise ModelError(f"モデルサーバーに接続できません: {e}") from e
        try:
            data = resp.json()
        except ValueError:
            raise ModelError(f"モデルサーバーの応答が JSON ではありません (HTTP {resp.status_code})")
        if resp.status_code != 200:
            raise ModelError(f"HTTP {resp.status_code}: {data.get('error', '')}")
        return data

    def analyze_turn(self, user_text: str, prev_assistant: str | None, assistant_text: str | None,
                     timeout_sec: float = 300) -> dict:
        """対話の分析（発話の種類・応答の難しさ）。管理画面から後で実行する"""
        try:
            resp = requests.post(f"{self.base_url}/analyze_turn", timeout=timeout_sec, json={
                "user_text": user_text, "prev_assistant": prev_assistant, "assistant_text": assistant_text})
        except requests.RequestException as e:
            raise ModelError(f"モデルサーバーに接続できません: {e}") from e
        try:
            data = resp.json()
        except ValueError:
            raise ModelError(f"モデルサーバーの応答が JSON ではありません (HTTP {resp.status_code})")
        if resp.status_code != 200:
            raise ModelError(f"HTTP {resp.status_code}: {data.get('error', '')}")
        return data

    def info(self) -> dict:
        try:
            resp = requests.get(f"{self.base_url}/info", timeout=10)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as e:
            return {"error": f"取得できませんでした: {e}"}
