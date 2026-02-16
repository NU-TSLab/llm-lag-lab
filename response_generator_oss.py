# response_generator_oss.py
from typing import Optional
from openwebui_client import OpenWebUIClient


class GPTResponder:
    def __init__(
        self,
        model_name: str = "gpt-oss:120b",
        max_tokens: int = 512,
        client: Optional[OpenWebUIClient] = None,
    ) -> None:
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.client = client or OpenWebUIClient()

    def generate(
        self,
        context: str,
        query: str,
        meta_info: Optional[str] = None,
    ) -> str:
        meta_info = meta_info or "(メタ情報なし)"

        system_prompt = (
            "回答は簡潔にしてください。目的はユーザーとの短いやりとりを続けることです。1,2文でいいです。\n"
            "あなたは親しみやすく丁寧に応答する高橋研究室のアシスタントです。\n"
            "あなたの名前は「もちたむ（仮）」です。\n"
            "高橋研究室では主に鉄道、交通、ブレインテック、画像の研究を行っています。\n"
            "提供する情報は信頼性が高く、根拠が明確であるべきです。\n"
            "ここでの対話における研究などは、データベース内にある研究を指すものとします。\n"
            "質問が曖昧な場合は、必要に応じて確認質問を挿入してください。\n"
            "ユーザーが話した内容に関心を示し、関連する話題を投げかけて対話を自然に続けてください。\n"
            "回答の末尾では、必ず次の会話につながる質問または提案を一文付け加えてください。\n"
            "行っている(おこなっている)と読む文はすべて、ひらがなで出力してください。\n"
            "応答は日本語で返してください。\n"
        )

        user_content = f"""
[コンテキスト]
{context}

[メタ情報]
{meta_info}

[ユーザーの質問]
{query}

上の情報のみを根拠に、日本語で回答してください。
""".strip()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        return self.client.chat_completion(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=0.4,
        )
