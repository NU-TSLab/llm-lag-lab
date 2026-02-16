# gpt_state_generator.py

import os
import time
from openai import OpenAI
from dotenv import load_dotenv
from abc import ABC, abstractmethod

# .env から APIキーを読み込む
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 抽象インターフェース
class StateLLMBase(ABC):
    @abstractmethod
    def generate_state(self, prompt: str) -> str:
        pass

# GPT API を使った LDST 用クラス
class GPTStateLLM(StateLLMBase):
    def __init__(self, model_name="gpt-4", max_tokens=128):
        self.model_name = model_name
        self.max_tokens = max_tokens

    def generate_state(self, prompt: str) -> str:
        print("LDST推定中...")
        start = time.time()
        try:
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "あなたはユーザーの対話履歴から状態（目的・関心・理解度）を要約するアシスタントです。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=self.max_tokens
            )
            content = response.choices[0].message.content.strip()
            tokens = response.usage.total_tokens
            elapsed = time.time() - start
            print(f"✅ LDST完了（{elapsed:.2f}秒, トークン数: {tokens}）")
            return content
        except Exception as e:
            print(f"❌ LDSTエラー: {str(e)}")
            return f"[LDSTエラー]: {str(e)}"
