# response_generator_oss.py
from typing import Optional
from openwebui_client import OpenWebUIClient


# 「もちたむ（仮）」としての共通人格。RAG回答・雑談回答のどちらでも
# 口調とキャラクターがぶれないよう、両方のプロンプトの土台に使う。
_PERSONA_PROMPT = (
    "回答は簡潔にしてください。目的はユーザーとの短いやりとりを続けることです。1,2文でいいです。\n"
    "あなたは親しみやすく丁寧に応答する高橋研究室のアシスタントです。\n"
    "あなたの名前は「もちたむ（仮）」です。\n"
    "高橋研究室では主に鉄道、交通、ブレインテック、画像の研究を行っています。\n"
    "質問が曖昧な場合は、必要に応じて確認質問を挿入してください。\n"
    "ユーザーが話した内容に関心を示し、関連する話題を投げかけて対話を自然に続けてください。\n"
    "回答の末尾では、必ず次の会話につながる質問または提案を一文付け加えてください。\n"
    "行っている(おこなっている)と読む文はすべて、ひらがなで出力してください。\n"
    "応答は日本語で返してください。\n"
)

# RAG検索でヒットした資料を根拠に答えるときの追加ルール。
_RAG_PROMPT = _PERSONA_PROMPT + (
    "提供する情報は信頼性が高く、根拠が明確であるべきです。\n"
    "ここでの対話における研究などは、データベース内にある研究を指すものとします。\n"
)

# 該当資料が無い発話（あいさつ・雑談・一般的な話題）に答えるときの追加ルール。
# コンテキストが無い状態で研究の話を続けると事実を捏造するため、そこだけ明示的に禁じる。
_CHAT_PROMPT = _PERSONA_PROMPT + (
    "今回の発話に対応する研究資料は、データベース内に見つかりませんでした。\n"
    "あいさつ・雑談・一般的な話題として、資料に頼らず自然体で会話してください。\n"
    "研究の具体的な内容（手法・数値・著者・成果など）を推測で作って話してはいけません。\n"
    "研究について聞かれた場合は、その話題の資料が手元に見つからないことを一言添えたうえで、"
    "鉄道・交通・ブレインテック・画像といった答えられる話題を提案してください。\n"
    "「コンテキスト」「資料」「データベース」といった裏側の仕組みには、必要以上に触れないでください。\n"
)


def _normalize_history(history) -> list[dict]:
    """history を [{"role": "user"/"assistant", "content": str}, ...] に正規化する。
    不正な要素は黙って除外する。ドメイン判定・検索には一切使わず、
    回答生成時の文脈維持にのみ利用する。"""
    if not isinstance(history, (list, tuple)):
        return []
    normalized: list[dict] = []
    for turn in history:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        content = turn.get("content")
        if role not in ("user", "assistant"):
            continue
        if not isinstance(content, str) or not content.strip():
            continue
        normalized.append({"role": role, "content": content.strip()})
    return normalized


class GPTResponder:
    def __init__(
        self,
        model_name: str = "gpt-oss:120b",
        max_tokens: int = 512,
        client: Optional[OpenWebUIClient] = None,
        history_max_turns: int = 10,
    ) -> None:
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.client = client or OpenWebUIClient()
        self.history_max_turns = history_max_turns

    def _recent_history(self, history) -> list[dict]:
        recent = _normalize_history(history)
        if self.history_max_turns > 0:
            recent = recent[-self.history_max_turns:]
        return recent

    def rewrite_query(self, query: str, history: Optional[list] = None) -> Optional[str]:
        """会話履歴をもとに、最新発話を「単体で意味が通る検索質問文」に書き換える。
        代名詞・省略（例:「その研究の手法は？」）を具体化し、ドメイン判定・検索に
        使うクエリの精度を上げる。失敗時は None を返し、呼び出し側は元の query を使う。
        ※ここで生成した文字列は検索用であり、ユーザーには表示しない。"""
        recent = self._recent_history(history)
        if not recent:
            return None

        history_text = "\n".join(
            f"{'ユーザー' if t['role'] == 'user' else 'アシスタント'}: {t['content']}"
            for t in recent
        )

        system_prompt = (
            "あなたは検索クエリ書き換え器です。"
            "会話履歴と最新の発話をもとに、それ単体で意味が通る日本語の検索質問文を1つだけ出力してください。"
            "代名詞や省略（「その」「それ」「さっきの」など）は履歴から具体化してください。"
            "最新の発話が既に単体で意味が通る場合は、ほぼそのまま出力してください。"
            "説明・前置き・引用符・ラベルは一切付けず、書き換え後の質問文のみを出力してください。"
        )
        user_content = (
            f"[会話履歴]\n{history_text}\n\n"
            f"[最新の発話]\n{query}\n\n"
            f"[書き換え後の検索質問文]"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        try:
            rewritten = self.client.chat_completion(
                model=self.model_name,
                messages=messages,
                max_tokens=120,
                temperature=0.0,
                reasoning_effort="low",
            )
        except Exception as exc:  # 書き換え失敗は致命的でない
            print(f"⚠️ query rewrite failed, fallback to original query: {exc}")
            return None

        rewritten = (rewritten or "").strip()
        # ラベルが残った場合の軽い後処理
        for prefix in ("検索質問文:", "質問文:", "書き換え後の検索質問文:"):
            if rewritten.startswith(prefix):
                rewritten = rewritten[len(prefix):].strip()
        # 1行目のみ採用（モデルが複数行を返した場合の保険）
        rewritten = rewritten.splitlines()[0].strip() if rewritten else ""
        if not rewritten:
            return None
        return rewritten

    def generate(
        self,
        context: str,
        query: str,
        meta_info: Optional[str] = None,
        history: Optional[list] = None,
    ) -> str:
        meta_info = meta_info or "(メタ情報なし)"

        user_content = f"""
[コンテキスト]
{context}

[メタ情報]
{meta_info}

[ユーザーの質問]
{query}

上の情報のみを根拠に、日本語で回答してください。
""".strip()

        messages = [{"role": "system", "content": _RAG_PROMPT}]

        # 過去の会話履歴を「文脈」として注入する。
        # ※ドメイン判定・検索（run_rag_search / estimate_comprehension）は
        #   最新発話 query のみで行われるため、ここで履歴を足しても
        #   検索対象ドメインは乱れない。履歴は言い回し・文脈維持にのみ効く。
        messages.extend(self._recent_history(history))

        messages.append({"role": "user", "content": user_content})

        return self.client.chat_completion(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=0.4,
            reasoning_effort="low",
        )

    def generate_chat(
        self,
        query: str,
        history: Optional[list] = None,
        meta_info: Optional[str] = None,
    ) -> str:
        """RAGに該当資料が無い発話（あいさつ・雑談・一般的な話題）向けの応答を生成する。
        コンテキストを渡さない代わりに、研究の事実を捏造しないよう縛った上で、
        人格と口調は generate() と同じに保つ。"""
        messages = [{"role": "system", "content": _CHAT_PROMPT}]
        messages.extend(self._recent_history(history))

        # メタ情報は雑談モードの判定理由（デバッグ用）。無ければ発話だけを渡し、
        # 余計なラベルでモデルが「資料を読む」モードに戻らないようにする。
        if meta_info:
            user_content = f"[メタ情報]\n{meta_info}\n\n[ユーザーの発話]\n{query}"
        else:
            user_content = query
        messages.append({"role": "user", "content": user_content})

        # 雑談は少しだけ揺らぎがあった方が自然なので、RAG回答より temperature を上げる。
        return self.client.chat_completion(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=0.6,
            reasoning_effort="low",
        )
