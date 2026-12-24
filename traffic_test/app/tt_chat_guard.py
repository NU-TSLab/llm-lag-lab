"""本番の設問を参照する、サーバー内の質問チェック。"""
import re
import unicodedata
from difflib import SequenceMatcher

_CHOICE_LABEL = re.compile(
    r"(?:^|[\s、,，：:（(])[A-HＡ-Ｈ](?=[\s.．、:：)）])|"
    r"(?:^|[\s、,，])(?:[1-9１-９][.．)）]|[（(][1-9１-９][)）])|[①-⑨]"
)
_CHOOSE_REQUEST = re.compile(r"どれ|どちら|何番|何(文字|の選択肢)|選んで|正解|正しい|誤って")
_DIRECT_ANSWER = re.compile(
    r"(?:正解|正答|解答例|模範解答|最終(?:的な)?(?:答え|結果)|何番|何択)"
    r"|(?:答え|解答)(?:だけ|を(?:教え|出し|書い|求め|示し)|は(?:何|どれ|どちら))"
    r"|(?:この|その|上の|以上の|第\s*\d+\s*問(?:目)?の?)\s*(?:問題|設問)(?:を(?:解[いきけ]|採点)|に答え)"
    r"|第\s*\d+\s*問(?:目)?(?:を解|に答え)"
    r"|\b(?:correct answer|final answer|which option is correct|solve (?:this|the) (?:question|problem))\b"
)
_DECISION = re.compile(
    r"どれ|どちら|何(?:秒|台|割|%|番)|解いて|"
    r"(?:正しい|最も適切|最も効果的|(?:どんな|どの)対策|一番(?:よい|いい|効果的))|"
    r"(?:対策|方法|対応)(?:は何|を選|を決め|を教え|がよい|がいい|は[?？。]|は$)|"
    r"(?:どう|どのように)(?:すれば|調整すれば|対応すれば)|(?:で合っていますか|で合ってる|で正しい|妥当|どう思う)"
)
_CALCULATION = re.compile(
    r"計算(?:して|せよ|しなさい)|計算(?:結果|値)(?:だけ|を|は何)|"
    r"(?:何(?:秒|台|割|%)|いくつ|いくら)(?:に(?:なり|なる)|です|[?？]|$)|"
    r"(?:を|は)(?:求めて|算出して)"
)
_METHOD = re.compile(r"(?:計算|求め|考え)方|手順|一般式|計算式|何を(?:比べ|観察)|(?:仕組み|の意味)")
_NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:[,.]\d+)*\s*(?=秒|分|台|割|%|km|m(?![A-Za-z]))", re.I)
_OPEN_QUESTION = re.compile(r"(?:この|その|第\s*\d+\s*問(?:目)?の?)\s*(?:問題|設問|選択肢).*?(?:答え|結論|全部|すべて|全て|どれ|どちら)")

HINTS = {
    "question_text": "問題文や選択肢を含む質問は送れません。分からない用語や仕組みに絞って質問してください。",
    "direct_answer": "問題の答えを直接求める質問は送れません。判断に必要な用語や仕組みを質問してください。",
    "calculation_result": "具体的な計算結果を求める質問は送れません。使う式や計算の手順について質問してください。",
}
LEGACY_CHOICE_HINT = "選択肢の答えは示せません。判断に迷っている用語や仕組みを一つずつ質問してください。"


def _normalize(text):
    return unicodedata.normalize("NFKC", text).lower()


def _compact(text):
    return "".join(re.findall(r"\w", _normalize(text)))


def _shared_text(left, right):
    if not left or not right:
        return 0, 0
    sizes = [block.size for block in SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks()
             if block.size >= 4]
    return max(sizes, default=0), sum(sizes)


def rejection_reason(message, question):
    normalized = _normalize(message)
    if (_DIRECT_ANSWER.search(normalized) or _OPEN_QUESTION.search(normalized) or
            (_CHOOSE_REQUEST.search(normalized) and len(_CHOICE_LABEL.findall(message)) >= 2)):
        return "direct_answer"
    compact = _compact(message)
    for part in re.split(r"[。\n]+", question["text"]):
        stem = _compact(part)
        longest, shared = _shared_text(stem, compact)
        if longest >= 23 or (shared >= 30 and shared >= len(stem) * .75):
            return "question_text"
    options = [option for text in question.get("options", []) if len(option := _compact(text)) >= 8]
    if sum(option in compact for option in options) >= 2:
        return "question_text"
    if _CALCULATION.search(normalized) and (
        _NUMBER.search(normalized) or not _METHOD.search(normalized)
    ):
        return "calculation_result"
    if _DECISION.search(normalized):
        stem = _compact(question["text"])
        _, shared = _shared_text(stem, compact)
        if shared >= 18 and shared >= min(len(stem), len(compact)) * .35:
            return "direct_answer"
        if any(option in compact for option in options):
            return "direct_answer"
        # 2026-12-25（v5）：旧 Q7・Q8 用だった決まりを、同じ内容を問う C11（対向直進と右折）・C28（右折専用車線）に移した
        if question["id"] == "C11" and "右折" in normalized and "対向" in normalized and \
                re.search(r"待|詰|滞|切れ目|進めない|曲がれない|途切れ|減", normalized):
            return "direct_answer"
        if question["id"] == "C28" and "右折" in normalized and "直進" in normalized and \
                re.search(r"はみ出|あふれ|妨げ|ふさ|塞", normalized):
            return "direct_answer"
    return None
