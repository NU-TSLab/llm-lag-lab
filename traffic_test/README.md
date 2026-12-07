# traffic_test：信号制御の論文 10 本から RAG 用 DB（traffic_test_db）を作る

**実験サイト（新しいテストモデル）は [app/README.md](app/README.md)。Test_system とは独立して動く（2026-12-07）。**

`PDF/` の論文 10 本からテキストを取り出し、整形・チャンク分割・埋め込みをして、PostgreSQL（pgvector）に
新しい DB **`traffic_test_db`** を作った。テーブルの構成と埋め込みモデルは既存の `ragdb` と同じなので、
Test_system のモデルサーバーは `model_config.json` の `rag_db` を `traffic_test_db` にすれば検索できる（下の「使うときの注意」も参照）。

既存のファイル・DB（ragdb など）は変更していない。作ったものはすべてこのフォルダと `traffic_test_db` の中にある。

## 手順（traffic_test で実行）

```bash
../rakuten-env/bin/python scripts/01_extract_raw.py          # PDF → work/raw/*.txt（表の中の文字は除く）
../rakuten-env/bin/python scripts/02_clean_chunk.py          # 整形 → work/clean/*.md、チャンク → work/chunks/*.jsonl
nice -n 10 ../rakuten-env/bin/python scripts/03_build_db.py  # 埋め込み → traffic_test_db（作り直しは --recreate）
nice -n 10 ../rakuten-env/bin/python scripts/04_check_search.py   # 検索の確認 → work/search_check.md
nice -n 10 ../rakuten-env/bin/python scripts/05_extract_terms.py --embed   # 専門用語辞書 → work/terms/
nice -n 10 ../rakuten-env/bin/python scripts/06_try_vocab_score.py         # 新しい辞書で専門語彙難易度を試算
```

| ファイル | 内容 |
|---|---|
| `scripts/docs_config.py` | 論文ごとの設定：書誌情報（metadata に入れる）・使うページ・捨てる行（柱・ノンブル等）・OCR の読み違いの置き換え |
| `scripts/01_extract_raw.py` | PyMuPDF でページごとにテキストを取り出す。表検出で見つかった表の中の文字は除く（`work/raw/tables_removed.csv`） |
| `scripts/02_clean_chunk.py` | 規則だけで整形（LLM は使わない・言い回しは変えない）し、見出しごとにチャンクに分ける |
| `scripts/manual/` | OCR が崩れた 2 本（1968 年・1998 年の論文）を手作業で整えた本文と、その記録（`manual/README.md`） |
| `scripts/03_build_db.py` | `traffic_test_db` を作り、PLaMo 埋め込み（`embedding_utils.PlamoEmbedder`、2048 次元）で保存する |
| `scripts/04_check_search.py` | 初学者らしい質問・専門用語の質問で検索し、上位のチャンクを確かめる |
| `work/clean/*.md` | 整形した本文（チャンクにする前）。目で確かめるときはこれを読む |
| `work/chunks/*.jsonl`, `summary.csv` | チャンク（論文・順番・見出し・本文）と、論文ごとの件数 |
| `work/traffic_test_db_documents.csv` | DB に入れたチャンクの一覧（doc_id・metadata_id・本文） |
| `scripts/05_extract_terms.py` | 論文から語を取り出し（GiNZA の固有表現抽出＋複合名詞）、語彙難易度辞書で 3 以上の語だけを専門用語辞書にする |
| `scripts/06_try_vocab_score.py` | Test_system/estimation_v2.py の計算を、辞書だけ差し替えて試す（estimation_v2.py は変更しない） |
| `work/terms/traffic_technical_terms.json` / `.csv` / `_emb.npy` | 専門用語辞書 1,942 語（estimation_v2 が読む形：term・level 0〜3）と PLaMo 埋め込み（行の順は .json と同じ） |
| `work/terms/traffic_terms_all.csv` | 候補 5,196 語すべてと、採用・不採用の理由 |

## 整形とチャンク分割の方針

- 本文として使う範囲：表紙・目次・図表目次・参考文献・謝辞・付録（プログラムコード）は除く。論文冒頭の要旨（日本語）は「## 要旨」として残す
- 除いたもの：ページの柱・ノンブル・掲載誌名、表の中の文字、図の中の文字、崩れた数式、図の出典の注記。図表の題は「［図2.8 信号現示の例］」の形で残す
- PDF の折り返しの改行をつなぎ、章・節の番号を Markdown の見出し（## / ### / ####）にした
- チャンク：既存の ragdb と同じく見出しごと。長い節は文の切れ目で 600 字程度までに分け、分けた各チャンクの先頭にも節の見出しを付けた。
  見出しだけ・短すぎる断片は隣とまとめた。論文の中ではチャンクを本文の順に保存しているので、前後のチャンクの取得（neighbor_chunks）もそのまま使える

## 論文とチャンク数

| metadata_id | pdf_name | 題名 | チャンク |
|---|---|---|---|
| 1 | 000948103.pdf | 信号サイクルの見直しによる渋滞対策の有効性の検証（千葉国道事務所） | 15 |
| 2 | F-8.pdf | 青丸表示中の右折車のギャップアクセプタンス挙動の分析（日大理工 2019） | 6 |
| 3 | F1-17.pdf | 右折専用車線における右折車のギャップアクセプタンスと交通容量に関する分析（日大理工 2018） | 8 |
| 4 | OMT_Vol58_002JP.pdf | 複数信号機制御における強化学習と交通工学の融合的アプローチの考察（オムロン 2025） | 27 |
| 5 | T03370-001.pdf | プローブ情報を活用した遅れ時間のAI短期予測に基づく信号制御手法の構築（都立大 修士論文 2023） | 97 |
| 6 | ar2021hp056.pdf | 信号交差点における飽和交通流率の実態調査とその推定手法（国総研 2021） | 6 |
| 7 | jtfkjs0000002vck.pdf | 路面上における雪氷の有無の違いによる飽和交通流率の経年的変化（寒地土木研究所） | 12 |
| 8 | mstf1998-02.pdf | 信号機制御の現状と高度化の展望 ―オフセット制御―（日立 1998） | 12 |
| 9 | ri-haku_ko_1.pdf | 成熟社会を背景とした交通信号制御の高度化に関する研究（南山大 博士論文 2017） | 223 |
| 10 | sk020003011.pdf | 広域交通制御における信号オフセットのプログラム形成のひとつの方法（東大生研 1968） | 10 |
| | | 合計 | 416 |

博士論文（ri-haku_ko_1）の第 2 章「交通信号制御の基礎事項」に、サイクル長・スプリット・オフセット・飽和交通流率・需要率・遅れ時間などの
定義が教科書的にまとまっている。初学者向けの説明の根拠はここから取られやすい。

## 専門用語辞書（理解度推定用、work/terms/）

- 本文：整形した `work/clean/*.md`。語の候補は GiNZA（ja_ginza）の固有表現抽出（数・日時・人名・地名・組織などのラベルは除く）と、
  UniDic で取り出した連続する名詞のまとまり（複合名詞）とその中の名詞。GiNZA の固有表現抽出だけでは「需要率」「系統制御」などが取れないため複合名詞を足した。
  候補は理解度推定（estimation_v2）と同じ UniDic の切り方で名詞だけでできた語に限り、論文全体で 2 回以上出た語だけにした
- 採用の基準（2026-12-07 の指示）：語彙難易度辞書（BCCWJ の語彙表、難易度 1〜5）で **難易度 3 以上** の語。
  辞書にない語（「サイクル長」「交通容量」などの複合語。BCCWJ の語彙表は短い単位の語だけなので複合語は載っていない）は 3 以上とみなす
- level（estimation_v2 の 0〜3）：語彙難易度 3 → 1、4 → 2、5 と辞書にない語 → 3
- 結果：1,942 語（level 1：259、2：107、3：1,576）。問題の重要語は「感応制御」（論文に 1 回だけ）を除き入っている（「感応」は入っている）
- 弱いところ：辞書にない複合語をすべて難しい語とみなすため、「交差点」「交通量」「本研究」「可能性」「具体的」や地名を含む語（医療センター正門前など）も入っている

## 使うときの注意（今の実験システムをそのまま向けたときに起きること）

- `model_config.json` の pipeline v2 は `search_pdf_names` で前の 9 本（16_0010.pdf など）だけを検索する。そのまま `rag_db` だけ替えると何も見つからない。
  新しい設定では `search_pdf_names` を `null`（全論文）にする
- 応答の共通プロンプト（prompts_v5 / v7 の prompt_texts）は前の 9 本専用：「研究の全体像（9 本の研究の一覧）」「コンピュータの中の実験で、実際の道路で使われたとは書かない」
  「鉄道などは扱っていない（範囲外として断る）」などがある。新しい論文には実道路での実証実験（000948103・jtfkjs）や実務の解説が含まれるので、新しいテスト用のプロンプトが要る
- 検索の補いに使う「日常の言葉 → 論文の用語」の対応表（model_server_v7）も前の 9 本の用語
- 理解度推定の専門語彙辞書（Test_system/difficulty_v2/new_technical_terms.json）は前の 9 本から作られている。
  新しい論文の主な用語のうち、飽和交通流率・交通容量・臨界ギャップ・ギャップアクセプタンス・溢流・損失時間・車頭時間・車両感知器・プローブ情報・全赤時間 などは辞書になく、
  最も近い語との類似度（0.85 以上）か BCCWJ の頻度で決まる
- 鉄道の遅延予測は今回は対象外（2026-12-07 の指示）。`PDF/` の 10 本はすべて道路の信号制御で、この DB も信号制御だけを扱う
