"""被験者への依頼書（A4 1枚・QR コードつき）を PDF にする（2026-12-03）
- 本番は、この紙の QR コードを読み取って実験の画面（app_v7）を開いてもらう
- 書く内容：タイトル（やってほしいこと）／実施する理由／手順／回答するときの注意／データの取り扱い
- 実験のねらい（理解度に合わせた応答の調整、あり・なしの比較）は、結果に影響しないよう書かない
- QR コードの URL・連絡先・保管期間などは fill.json に書く（空なら記入欄。URL が空なら QR の代わりに空の枠）
- 使い方（Test_system で）：PYTHONPATH=<reportlab のある場所> ../rakuten-env/bin/python experiment_v7_20261202/7_participant_docs/make_flyer_pdf.py
  → participant_flyer_v7.pdf"""
import json
import os

from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
pdfmetrics.registerFont(TTFont("G", "/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf"))
pdfmetrics.registerFont(TTFont("M", "/usr/share/fonts/opentype/ipaexfont-mincho/ipaexm.ttf"))
FILL = json.load(open(os.path.join(HERE, "fill.json"), encoding="utf-8"))

TITLE = "AIチャットボットに質問して、<br/>交通分野の研究について学んでください"
INK, INK2, ACCENT, RULE, SOFT = colors.HexColor("#191919"), colors.HexColor("#555555"), colors.HexColor("#1b64be"), \
    colors.HexColor("#c8d3e0"), colors.HexColor("#eef4fb")
base = dict(fontName="M", fontSize=9.4, leading=13.8, textColor=INK, wordWrap="CJK")
S = {
    "kicker": ParagraphStyle("kicker", fontName="G", fontSize=10, leading=14, textColor=ACCENT),
    "title": ParagraphStyle("title", fontName="G", fontSize=18.5, leading=27, textColor=INK),
    "lead": ParagraphStyle("lead", **{**base, "fontSize": 9.8, "leading": 14.8}),
    "h": ParagraphStyle("h", fontName="G", fontSize=11.5, leading=15, textColor=ACCENT, spaceBefore=6, spaceAfter=2.5),
    "p": ParagraphStyle("p", **base),
    "cell": ParagraphStyle("cell", **{**base, "fontSize": 9.2, "leading": 12.5}),
    "cellh": ParagraphStyle("cellh", **{**base, "fontName": "G", "fontSize": 9.2, "leading": 12.5}),
    "li": ParagraphStyle("li", **{**base, "leftIndent": 13, "bulletIndent": 1, "bulletFontName": "M"}),
    "qr": ParagraphStyle("qr", fontName="G", fontSize=9, leading=12.5, textColor=INK, alignment=TA_CENTER),
    "foot": ParagraphStyle("foot", **{**base, "fontSize": 8.8, "leading": 13, "textColor": INK2}),
}


def f(key, width=8):
    """fill.json の値。空なら記入欄"""
    v = (FILL.get(key) or "").strip()
    return v if v else f'<font backColor="#fff4cc">&nbsp;【{key}{"&nbsp;" * (width * 2)}】&nbsp;</font>'


def P(t, s="p"):
    return Paragraph(t, S[s])


def bullets(items):
    return [Paragraph(t, S["li"], bulletText="・") for t in items]


def qr_box(size=36 * mm):
    """参加用URL の QR コード。URL が空なら、貼り付け用の空の枠"""
    url = (FILL.get("参加用URL") or "").strip()
    d = Drawing(size, size)
    if url:
        d.add(Rect(0, 0, size, size, strokeColor=None, fillColor=colors.white))  # 読み取りやすいよう、QR の周りは白
        w = QrCodeWidget(url, barLevel="M")
        w.barWidth, w.barHeight = size, size
        d.add(w)
    else:
        d.add(Rect(0, 0, size, size, strokeColor=INK2, strokeDashArray=[3, 2], fillColor=colors.HexColor("#fff4cc")))
        d.add(String(size / 2, size / 2 - 3, "QRコード", fontName="G", fontSize=10, textAnchor="middle", fillColor=INK2))
    return d


W = 174 * mm
story = []

# ---------- 見出し（左）と QR コード（右） ----------
head = [P("研究へのご協力のお願い", "kicker"), Spacer(1, 1), P(TITLE, "title"), Spacer(1, 3),
        P("交通分野の研究について答える AI チャットボットに、自由に質問してください。"
          "そのあと、研究の内容についての簡単なテストとアンケートに答えていただきます。", "lead"),
        Spacer(1, 3),
        P(f"<font name='G'>所要時間</font>　約30〜50分<br/>"
          f"<font name='G'>必要なもの</font>　学籍番号、スマートフォンかパソコン<br/>"
          f"<font name='G'>謝礼</font>　{f('謝礼', 6)}", "lead")]
qr = [qr_box(), Spacer(1, 3), P("読み取って<br/>実験を始める", "qr")]
t = Table([[head, qr]], colWidths=[W - 46 * mm, 46 * mm])
t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (1, 0), (1, 0), "CENTER"),
                       ("LEFTPADDING", (0, 0), (0, 0), 0), ("RIGHTPADDING", (0, 0), (0, 0), 8),
                       ("BACKGROUND", (1, 0), (1, 0), SOFT), ("TOPPADDING", (1, 0), (1, 0), 8),
                       ("BOTTOMPADDING", (1, 0), (1, 0), 8)]))
story += [t, Spacer(1, 2)]

# ---------- 1. 理由 ----------
story += [P("1．この実験を行う理由", "h"),
          P("この実験では、"
            "<font name='G'>交通分野をあまり知らない人が AI チャットボットに質問して学ぶとき、どのような質問をして、"
            "どのくらい内容が分かるようになるのか</font>を調べます。その結果を、学ぶ人にとって分かりやすい AI チャットボットづくりに役立てます。交通分野の知識は必要ありません。"
            "研究の詳しいねらいは、参加者全員の実験が終わったあとにお知らせします。")]

# ---------- 2. 手順 ----------
steps = [
    ("1", "QR コードを読み取り、学籍番号を入れて始める", "1分"),
    ("2", "画面の説明を読む（実験の流れ・質問のしかた）", "3分"),
    ("3", "質問1回目：AI チャットボットに自由に質問する", "10分"),
    ("4", "テスト1：練習のテスト（5問）", "約5分"),
    ("5", "質問2回目：テスト1を参考に、分からなかったことを質問する（自分で終了を押す）", "10〜20分"),
    ("6", "テスト2：本番のテスト（15問）", "約10〜15分"),
    ("7", "アンケート（12問）に答えて終了", "約3分"),
]
rows = [[P("順", "cellh"), P("やること", "cellh"), P("時間の目安", "cellh")]] + \
       [[P(a, "cellh"), P(b, "cell"), P(c, "cell")] for a, b, c in steps]
st = Table(rows, colWidths=[10 * mm, W - 38 * mm, 28 * mm])
st.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.6, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("ALIGN", (0, 0), (0, -1), "CENTER"), ("BACKGROUND", (0, 0), (-1, 0), SOFT),
                        ("BACKGROUND", (0, 1), (0, -1), SOFT),
                        ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]))
story += [P("2．手順", "h"), st]

# ---------- 3. 回答するときの注意 ----------
story += [P("3．回答するときの注意", "h")] + bullets([
    "<font name='G'>質問は、自分の言葉で自由に</font>してください。分からない言葉があれば「〇〇って何？」と聞き返してかまいません。",
    "<font name='G'>テストは、何も見ずに自分の考えで</font>答えてください。インターネット検索、ほかの AI、ノートなどは使わず、ほかの人とも相談しないでください。",
    "テストの点数が成績などに影響することはありません。分からない問題があっても、気にせず最後まで進めてください。",
    "質問の中に、氏名・住所などの<font name='G'>個人情報を書かない</font>でください。",
    "静かな場所で、<font name='G'>最後まで続けて</font>行ってください。画面を閉じてしまったときは、もう一度 QR コードを読み取り、"
    "同じ学籍番号を入れると続きから再開できます。",
    "参加は1人1回です。これから参加する人に、テストの内容を教えないでください。",
])

# ---------- 4. データの取り扱い ----------
story += [P("4．データの取り扱い", "h")] + bullets([
    "記録するのは、学籍番号、チャットでの質問と AI の回答、画面ごとの時間、テストとアンケートの回答です。",
    "データは研究の目的だけに使います。分析では学籍番号を番号に置き換え、発表や論文で個人が分かる形で出すことはありません。",
    "チャットボットの処理とデータの保存は、研究室が管理するサーバーで行います。データは "
    f"{f('保管期間', 5)} まで保管したあと、消去します。",
    "参加は自由です。途中でやめても、参加しなくても、不利益はありません。"
    f"参加後でも {f('撤回の期限', 5)} までに申し出れば、あなたのデータを消去します。",
])

# ---------- 問い合わせ先 ----------
story += [Spacer(1, 5),
          P(f"<font name='G'>問い合わせ先</font>　{f('実施者の所属', 6)}　{f('実施者の氏名', 4)}<br/>"
            f"連絡先：{f('実施者の連絡先', 6)}　研究責任者：{f('研究責任者（指導教員）', 3)}", "foot")]

out = os.path.join(HERE, "participant_flyer_v7.pdf")
doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=12 * mm, bottomMargin=10 * mm,
                        title="AIチャットボットに質問して、交通分野の研究について学んでください", author="")
doc.build(story)
print(out)
