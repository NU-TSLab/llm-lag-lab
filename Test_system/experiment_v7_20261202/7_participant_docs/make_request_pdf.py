"""被験者への依頼資料（研究へのご協力のお願い・同意書・同意撤回書）を PDF にする（2026-12-03）
- 内容は v7 の実験（app_v7）の画面・流れに合わせた。実験のねらい（理解度に合わせた応答の調整）は、結果に影響しないよう書かず、実験後に説明する
- 日時・場所・謝礼・連絡先などは fill.json に書く（空なら記入欄になる）
- 使い方（Test_system で）：PYTHONPATH=<reportlab のある場所> ../rakuten-env/bin/python experiment_v7_20261202/7_participant_docs/make_request_pdf.py
  → participant_request_v7.pdf"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
pdfmetrics.registerFont(TTFont("G", "/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf"))
pdfmetrics.registerFont(TTFont("M", "/usr/share/fonts/opentype/ipaexfont-mincho/ipaexm.ttf"))
FILL = json.load(open(os.path.join(HERE, "fill.json"), encoding="utf-8"))
TITLE = "AIチャットボットへの質問を通した学習に関する実験"

INK, INK2, ACCENT, RULE, SOFT = colors.HexColor("#191919"), colors.HexColor("#555555"), colors.HexColor("#1b64be"), \
    colors.HexColor("#c8d3e0"), colors.HexColor("#eef4fb")
base = dict(fontName="M", fontSize=10.3, leading=16.5, textColor=INK, wordWrap="CJK")
S = {
    "title": ParagraphStyle("title", fontName="G", fontSize=19, leading=28, textColor=INK, alignment=TA_CENTER),
    "sub": ParagraphStyle("sub", fontName="G", fontSize=11, leading=17, textColor=INK2, alignment=TA_CENTER),
    "h": ParagraphStyle("h", fontName="G", fontSize=12.5, leading=18, textColor=ACCENT, spaceBefore=9, spaceAfter=4),
    "p": ParagraphStyle("p", **base),
    "small": ParagraphStyle("small", **{**base, "fontSize": 9, "leading": 14, "textColor": INK2}),
    "cell": ParagraphStyle("cell", **{**base, "fontSize": 9.8, "leading": 14}),
    "cellh": ParagraphStyle("cellh", **{**base, "fontName": "G", "fontSize": 9.8, "leading": 14}),
    "li": ParagraphStyle("li", **{**base, "leftIndent": 15, "bulletIndent": 2, "bulletFontName": "M"}),
}


def f(key, width=8):
    """fill.json の値。空なら記入欄"""
    v = (FILL.get(key) or "").strip()
    return v if v else f'<font backColor="#fff4cc">&nbsp;【{key}{"&nbsp;" * (width * 2)}】&nbsp;</font>'


def P(t, s="p"):
    return Paragraph(t, S[s])


def bullets(items):
    return [Paragraph(t, S["li"], bulletText="・") for t in items]


def table(rows, widths, head=False):
    t = Table([[P(c, "cellh" if (head and i == 0) or j == 0 else "cell") for j, c in enumerate(r)] for i, r in enumerate(rows)],
              colWidths=widths)
    st = [("GRID", (0, 0), (-1, -1), 0.6, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
          ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
          ("BACKGROUND", (0, 0), (0, -1), SOFT)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), SOFT))
    t.setStyle(TableStyle(st))
    return t


def footer(c, doc):
    c.saveState()
    c.setFont("G", 8.5)
    c.setFillColor(INK2)
    c.drawString(20 * mm, 12 * mm, TITLE)
    c.drawRightString(190 * mm, 12 * mm, f"{doc.page}")
    c.restoreState()


W = 170 * mm
NB = "&nbsp;"
DATE = NB * 16 + "年" + NB * 10 + "月" + NB * 10 + "日"
DATE_S = NB * 10 + "年" + NB * 6 + "月" + NB * 6 + "日"
story = []
# ---------- 1. 研究へのご協力のお願い ----------
story += [P("研究へのご協力のお願い", "title"), Spacer(1, 2), P(TITLE, "sub"), Spacer(1, 8),
          P("このたびは、実験への参加をご検討いただき、ありがとうございます。この資料では、実験の目的、当日に行っていただくこと、"
            "記録するデータとその扱いについて説明します。お読みになり、参加に同意いただける場合は、3 ページの同意書にご記入ください。"
            "分からないことがあれば、いつでも実施者にお尋ねください。"),
          P("1. 研究の目的", "h"),
          P("AI のチャットボットに質問しながら、初めて触れる分野の研究内容を理解していく様子を調べます。"
            "結果は、人の理解を助けるチャットボットを作るために役立てます。"),
          P("実験の詳しいねらいは、結果に影響しないよう、実験が終わったあとに口頭で説明します。", "small"),
          P("2. 実施の概要", "h"),
          table([["日時", f("日時", 12)], ["場所", f("場所", 12)],
                 ["所要時間", "約 40〜60 分（説明・同意書の記入を含む）"],
                 ["参加いただける方", "大学生で、交通信号の制御について授業や研究で専門的に学んだことがない方。<br/>参加は 1 人 1 回です。"],
                 ["必要なもの", "学籍番号（最初の画面で入力します）"],
                 ["謝礼", f("謝礼", 12)]], [38 * mm, W - 38 * mm]),
          P("3. 当日の流れ", "h"),
          P("パソコンの画面の案内に沿って進みます。チャットボットは、交通分野の研究論文の内容をもとに答えます。"),
          Spacer(1, 4),
          table([["", "内容", "時間の目安"],
                 ["1", "受付・この資料の説明・同意書の記入", "約 5 分"],
                 ["2", "学籍番号を入力し、画面の説明（はじめに・質問のしかた）を読む", "約 3 分"],
                 ["3", "チャットボットに質問する（1 回目）。時間になると自動で次に進みます", "10 分"],
                 ["4", "テスト（1 回目・5 問）。練習です。2 回目の質問の参考にしてください", "約 5 分"],
                 ["5", "チャットボットに質問する（2 回目）。満足したら、または理解できたと思ったら「質問を終了」を押します", "制限なし（10〜20 分ほど）"],
                 ["6", "テスト（2 回目・15 問）", "約 10〜15 分"],
                 ["7", "アンケート（12 問）", "約 3 分"],
                 ["8", "終わりの説明（実験のねらいの説明）", "約 5 分"]],
                [10 * mm, W - 10 * mm - 42 * mm, 42 * mm], head=True),
          PageBreak()]

# ---------- 2. 実験中のお願い・データ・参加の自由 ----------
story += [P("4. 実験中のお願い", "h")]
story += bullets([
    "質問は、自分の言葉で自由に入力してください。回答に分からない言葉があれば、「〇〇って何？」と聞き返してかまいません。",
    "回答が表示されるまで、30 秒〜1 分ほどかかります。そのままお待ちください。",
    "インターネットでの検索、ほかの AI（ChatGPT など）、スマートフォンは使わないでください。ほかの参加者とも相談しないでください。",
    "テストの点数は、授業の成績や評価には関係しません。分かる範囲で答えてください。",
    "チャットには、氏名・住所・電話番号などの個人情報を書かないでください。",
    "気分が悪くなったときや、画面が動かなくなったときは、すぐに実施者に声をかけてください。",
    "テストの問題など実験の内容は、これから参加する人に話さないでください。"])
story += [P("5. 記録するデータ", "h"), P("実験では、次のデータを記録します。")]
story += bullets([
    "学籍番号（同じ方が 2 回参加しないようにするためと、同意の撤回に応じるために使います）",
    "チャットボットへの質問と、その回答の文",
    "入力や、回答を読むのにかかった時間などの操作の記録",
    "テストとアンケートの回答"])
story += [P("6. データの扱い", "h")]
story += bullets([
    "データは、この研究の目的にだけ使います。",
    "分析では学籍番号の代わりに番号を使います。学会発表や論文で、個人が分かる形で公表することはありません。"
    "質問の文を例として示す場合も、個人が分からない形にします。",
    "チャットボットの処理は、研究室が管理するサーバーで行います。",
    f"データは研究室で管理し、{f('保管期間', 6)}が過ぎたら削除します。"])
story += [P("7. 参加の自由と、同意の撤回", "h")]
story += bullets([
    "参加するかどうかは自由です。参加しなくても、不利益はありません。授業の成績や評価にも影響しません。",
    "実験の途中でも、理由を言わずにやめることができます。",
    f"実験のあとでも、{f('撤回の期限', 6)}までであれば、同意を撤回してデータの削除を申し出ることができます。"
    "4 ページの同意撤回書を実施者に渡すか、下の連絡先にご連絡ください（学籍番号でデータを探して削除します）。"])
story += [P("8. 問い合わせ先", "h"),
          table([["実施者", f"{f('実施者の所属', 8)}　{f('実施者の氏名', 6)}"], ["連絡先", f("実施者の連絡先", 14)],
                 ["研究責任者", f("研究責任者（指導教員）", 8)]], [38 * mm, W - 38 * mm]),
          PageBreak()]

# ---------- 3. 同意書 ----------
box = "□"
story += [P("実験参加の同意書", "title"), Spacer(1, 14),
          P(f"研究責任者　{f('研究責任者（指導教員）', 6)}　殿"), Spacer(1, 8),
          P(f"研究の名前：{TITLE}"), Spacer(1, 8),
          P("私は、「研究へのご協力のお願い」の説明を受け、次のことを理解しました（確認したら □ に ✓ を付けてください）。"), Spacer(1, 4)]
story += [Paragraph(t, S["li"], bulletText=box) for t in [
    "研究の目的と、当日に行うこと",
    "記録するデータと、その扱い",
    "参加は自由で、途中でやめても不利益がないこと",
    f"{f('撤回の期限', 6)}までであれば、同意を撤回してデータの削除を申し出られること",
    "実験の詳しいねらいは、実験のあとに説明されること"]]
sign = Table([[P("同意した日", "cellh"), P(DATE, "cell")],
              [P("学籍番号", "cellh"), P("", "cell")],
              [P("氏名（自署）", "cellh"), P("", "cell")]], colWidths=[38 * mm, W - 38 * mm], rowHeights=[13 * mm] * 3)
sign.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.6, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                          ("BACKGROUND", (0, 0), (0, -1), SOFT), ("LEFTPADDING", (0, 0), (-1, -1), 7)]))
staff = Table([[P("説明した者", "cellh"), P(f"所属・氏名：{f('実施者の氏名', 6)}" + NB * 8 + "説明した日：" + DATE_S, "cell")]],
              colWidths=[38 * mm, W - 38 * mm], rowHeights=[13 * mm])
staff.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.6, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("BACKGROUND", (0, 0), (0, -1), SOFT), ("LEFTPADDING", (0, 0), (-1, -1), 7)]))
story += [Spacer(1, 8), P("以上を理解したうえで、自分の意思で、この実験に参加することに同意します。"), Spacer(1, 12),
          sign, Spacer(1, 16), staff, Spacer(1, 10),
          P("同意書は 2 部作り、1 部をご本人、1 部を実施者が保管します。", "small"), PageBreak()]

# ---------- 4. 同意撤回書 ----------
story += [P("同意撤回書", "title"), Spacer(1, 14),
          P(f"研究責任者　{f('研究責任者（指導教員）', 6)}　殿"), Spacer(1, 8),
          P(f"研究の名前：{TITLE}"), Spacer(1, 10),
          P("私は、上の研究への参加に同意しましたが、その同意を撤回し、記録された私のデータを削除することを求めます。"), Spacer(1, 12)]
w = Table([[P("撤回する日", "cellh"), P(DATE, "cell")],
           [P("学籍番号", "cellh"), P("", "cell")],
           [P("氏名（自署）", "cellh"), P("", "cell")]], colWidths=[38 * mm, W - 38 * mm], rowHeights=[13 * mm] * 3)
w.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.6, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                       ("BACKGROUND", (0, 0), (0, -1), SOFT), ("LEFTPADDING", (0, 0), (-1, -1), 7)]))
story += [w, Spacer(1, 12),
          P(f"撤回できるのは {f('撤回の期限', 6)} までです。それより後は、データが個人と結び付かない形になっているため、削除できない場合があります。", "small"),
          P(f"提出先：{f('実施者の氏名', 6)}（{f('実施者の連絡先', 8)}）", "small")]

out = os.path.join(HERE, "participant_request_v7.pdf")
doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=16 * mm, bottomMargin=19 * mm,
                        title="研究へのご協力のお願い", author="", subject=TITLE)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(out)
