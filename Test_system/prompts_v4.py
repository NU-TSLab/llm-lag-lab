# ▶️ prompts_v4.py
# - 用語の意味を尋ねる質問への対応（2026-11-10）。既存の prompts.py・prompts_low0.py・prompts_v3.py は変更しない。model_server_v4.py が使う
# - 問題：「ロバストとは何ですか？」「プローブデータとは何ですか？」に「資料には説明が記載されていません」と断る
#   原因：論文（交通の 9 本）にはこれらの語の定義がなく、語が出てくるだけ（プローブデータは 1 か所、ロバストは 0 か所）。
#         共通プロンプトが「研究の内容は資料だけを根拠に」「資料に見つからなければそう伝える」としているため、
#         一般的な語の意味まで答えなくなっていた（main_level_2.py の応答プロンプトにはこの縛りがなく、LLM が一般的な意味で答えていた）
# - 対応（両条件・すべての理解度で同じ）
#   1. 共通プロンプト：研究固有の内容（手法・条件・結果・数値・著者）は今までどおり資料だけを根拠にし、
#      用語・一般的な考え方の意味は、資料に説明がなければ一般的な意味で答える。資料で使われていれば使われ方も添える
#   2. 用語の質問のとき、その語をそのまま含む資料のチャンクを足す（使われ方を添えられるように）
#   3. それでも断った応答になったときは、念押しを付けて 1 回だけ作り直す

import re

import prompts

V4_VERSION = "v4-2026-11-10b"

_OLD_SOURCE_RULE = "- 研究の内容は［資料］に書かれていることだけを根拠にしてください。資料にないことを推測で補ってはいけません。"
_NEW_SOURCE_RULE = (
    "- 研究の内容（どの研究で、どんな手法を使い、どんな条件で、どんな結果が出たか、数値、著者など）は、"
    "［資料］に書かれていることだけを根拠にしてください。資料にないことを推測で補ってはいけません。\n"
    "- 用語や一般的な考え方の意味を尋ねられ、［資料］にその説明がない場合は、断らずに、その語の一般的な意味を説明してください。"
    "資料でその語が使われているときは、資料の中でどんな場面で使われているかも一言添えてください。"
    "このとき「資料には説明がありません」とは書かないでください。")
_OLD_NOT_FOUND = "質問に関係する内容が資料にまったくない場合に限り、"
_NEW_NOT_FOUND = "研究についての質問で、関係する内容が資料にまったくない場合に限り（用語の意味を尋ねる質問は除く）、"

COMMON_SYSTEM_V4 = prompts.COMMON_SYSTEM_V2.replace(_OLD_SOURCE_RULE, _NEW_SOURCE_RULE).replace(_OLD_NOT_FOUND, _NEW_NOT_FOUND)
assert _NEW_SOURCE_RULE in COMMON_SYSTEM_V4 and _NEW_NOT_FOUND in COMMON_SYSTEM_V4

# 用語の意味を尋ねる質問か（「〜とは何ですか」「〜って何」「〜の意味は」「〜とはどういうこと」など）
_DEF_RE = re.compile(r"^(?:そもそも|ところで|では|じゃあ)?[、,\s]*[「『]?(?P<term>[^「」『』、。？?\s]{2,30}?)[」』]?\s*"
                     r"(?:とは|って|というのは|ていうのは|の意味)(?:何|なに|なん|どういう|どんな|何ですか|は)?")
_DEF_TAIL = re.compile(r"(とは|って|というのは|ていうのは|の意味)")
_DEF_ASK = re.compile(r"(何|なに|なん|どういう|どんな|意味|教えて|説明)")


def definition_term(question: str) -> str | None:
    """用語の意味を尋ねる質問なら、その語を返す（そうでなければ None）"""
    q = (question or "").strip()
    if len(q) > 60 or not _DEF_TAIL.search(q) or not _DEF_ASK.search(q):
        return None
    m = _DEF_RE.search(q)
    if not m:
        return None
    term = m.group("term").strip("「」『』")
    if term in ("それ", "これ", "あれ", "その", "この", "あの", "そういうの"):
        return None
    return term


# 断った応答（資料に説明・定義・記述がない、と答えたもの）
REFUSAL_RE = re.compile(r"(資料|論文|データベース)(には|に|では|の中に|の中には|から)?[^。]{0,40}"
                        r"(見つかり|見当たり|記載|書かれて|説明|定義|記述|情報)[^。]{0,15}(ません|ない|なかった)")


def is_refusal(text: str) -> bool:
    return bool(REFUSAL_RE.search(text or ""))


DEFINITION_NUDGE = (
    "\n\n［答え方の注意］これは用語の意味を尋ねる質問です。資料に説明がなくても断らず、「{term}」の一般的な意味を説明してください。"
    "「資料には説明がありません」「資料には直接の説明はないが」とは書かないでください。")

MENTION_MAX_CHUNKS = 2   # 用語をそのまま含むチャンクを足す数

# 語が資料に出てくるかをシステム側で調べて伝える（出てこない語に「資料では〜で使われています」と作り話をしないように。v4-2026-11-10b）
TERM_IN_SOURCES = ("\n\n［用語「{term}」について］この語は［資料］の中で使われています。一般的な意味を説明し、"
                   "資料の中でどんな場面で使われているかを、資料に書かれている範囲で一言添えてください。")
TERM_NOT_IN_SOURCES = ("\n\n［用語「{term}」について］この語は［資料］には出てきません。一般的な意味だけを説明してください。"
                       "「資料では〜」のように、資料での使われ方や資料との関係には触れないでください。")


def term_note(term: str, chunks) -> tuple[str, bool]:
    """（ユーザーの発話に足す文, 語が資料に出てくるか）"""
    found = any(term.lower() in (text or "").lower() for text, _ in chunks)
    return (TERM_IN_SOURCES if found else TERM_NOT_IN_SOURCES).format(term=term), found
