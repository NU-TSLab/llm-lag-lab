"""Check what the provided material and paper test actually require, without editing them."""
from common import *
import subprocess

def main():
    reading=ROOT/'1_reading_material (1).pdf';test=ROOT/'2_evaluation_test (1).pdf'
    text1=subprocess.check_output(['pdftotext','-layout',str(reading),'-'],text=True);text2=subprocess.check_output(['pdftotext','-layout',str(test),'-'],text=True)
    flat1=''.join(text1.split());flat2=''.join(text2.split())
    assert '電圧の掃引方向' in flat1 and 'ヒステリシス現象' in flat1
    assert '問13.' in flat2 and '現象の名称を何というか' in flat2 and 'ヒステリシス現象' in flat2
    assert '問7.' in flat2 and '誘電率が極めて高い' in flat2
    csv_new('verification/source_documents.csv',[dict(path=str(p),sha256=sha(p)) for p in [reading,test]])
    md_new('問題文と正解基準_追加確認.md','''# 配布資料・筆記テストの追加確認

原PDFを編集せず、pdftotextで本文を読み取って確認した。新しい正解ラベルや採点基準へ書き換えてはいない。

| 概念 | 筆記で要求されること | 口頭で要求されること | この違いから言える範囲 |
|---|---|---|---|
| ヒステリシス | 問13は電圧スキャンによる曲線のずれの説明を示し、現象名を4択から選ぶ | q5は現象名を示し、その内容を自分の言葉で説明する | 定義から名前を認識できることと、名前から定義を説明できることは同じ課題ではない |
| 室温の電荷分離 | 問7はエキシトンが解離できる理由を4択から選ぶ | q2は関連する理由を自力で説明する | 同じ知識領域でも選択肢の手掛かりの有無が異なる |
| 薄膜化・製造上の利点 | 問1・問2・問25等で要因・数値を選ぶ | q1はシリコンとの比較メリットを説明する | 総合点には数値の選択と説明の両方に対応しない要素もある |

配布資料はヒステリシスを、電圧の順／逆の掃引でI-V出力カーブが一致しないこととして記している。今回の主採点がこの本質を求めたことには資料上の根拠がある。ただしASRで「電流」と「電圧」が混同された可能性や、どこまで部分説明を高く評価するかは残るため、q5のAI採点を人間の確定正解にはしない。

口頭q2の「暖かさだけで電気を生み出す」という表現は、光励起と室温での電荷分離を混同させ得る。口頭q3の「発電層であるETL/HTL」という表現も、資料中のペロブスカイト発電層と電荷輸送層の区別とは異なる。質問文側の問題を回答者の理解不足へ一律に帰さない。

この確認は、筆記・口頭の課題形式が異なるという文書上の事実を示す。追加8名が失敗した心理的原因、暗記か理解か、推測で筆記を正解したかを実験的に確定したものではない。
''')
    print('Provided document assertions passed; original PDFs unchanged',flush=True)
if __name__=='__main__':main()
