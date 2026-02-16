# gpt_state_generator_oss.py
from typing import Optional
from openwebui_client import OpenWebUIClient


class GPTStateLLM:
    """
    LDST用の状態要約・質問の明確化を gpt-oss:120b で行うクラス
    """

    def __init__(
        self,
        model_name: str = "gpt-oss:120b",
        max_tokens: int = 256,
        client: Optional[OpenWebUIClient] = None,
    ) -> None:
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.client = client or OpenWebUIClient()

    def generate_state(self, prompt: str) -> str:
        """
        LDSTStateTracker から呼ばれる想定のメソッド。
        （元の GPTStateLLM と同じ名前にしてある）
        """
        messages = [
            {
                "role": "system",
                "content": (
                    "あなたは対話履歴を要約し、ユーザーの状態や意図を整理するアシスタントです。"
                    "重要なポイントを簡潔な日本語でまとめてください。"
                ),
            },
            {"role": "user", "content": prompt},
        ]
        return self.client.chat_completion(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=0.2,
        )
