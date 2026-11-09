# 理解度推定の辞書・例文の作り直し（2026-11-09）

既存のファイル・フォルダ・DB は変更していない（読むだけ）。このフォルダの中だけで作成した。
（例外の報告：実験 DB を読み取り専用で開いたときに、SQLite が `Test_system/instance/experiment.db-wal`（0 バイト）と `experiment.db-shm` を自動で作った。`experiment.db` 本体は変わっていない。以後は作らない開き方に変えた）

## 成果物（out/）

| ファイル | 内容 |
|---|---|
| `new_technical_terms.csv` / `.json` | 新しい専門用語辞書 4,035 語（難易度 0〜3、出現回数、BCCWJ の頻度、難易度の決め方） |
| `new_technical_terms_emb.npy` | 辞書の語の PLaMo 埋め込み（行の順は .json と同じ） |
| `new_sentence_examples.csv` / `.json` | 新しい文章難易度の例文 341 件（初級=1・中級=2・上級=3、jReadability の判定値つき） |
| `old_sentences_jreadability.csv` | 従来の例文 75 件を jReadability で判定し直した結果 |
| `user_inputs_jreadability.csv` | 実験の入力 39 件の jReadability の判定 |
| `eval_*.json` | 評価の結果（従来と新しいものの比較） |
| `new_sentence_examples_len45.json` | 長さを 45 文字以下にそろえた版（評価が悪かったので不採用、比較用に残す） |

## スクリプト（scripts/）
- `jread.py`：jReadability（Lee & Hasebe の式。`jreadability` パッケージ、UniDic-lite）。4.5 以上 初級、2.5 以上 中級、それ未満 上級
- `extract_candidates.py` → `rate_terms.py` / `rate_abbrev.py` → `build_dictionary.py --embed`：辞書を作る
- `gen_sentences.py` / `gen_level.py` → `select_sentences.py`：例文を作る
- `new_vocab.py`：新しい専門語彙難易度の計算
- `eval_sentence.py` / `eval_vocab.py` / `eval_combined.py`：評価

実行は `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 ../rakuten-env/bin/python scripts/...`（既存フォルダに .pyc を書かないため）。
パッケージ（jreadability・fugashi・unidic-lite）は `pylib/` にだけ入れた（rakuten-env は変更していない）。

## システムに入れるには（今回は行っていない）
現在のシステムは ragdb の `technical_terms`・`sentence_difficulty` と `estimation_trace.py` / `specialized_utils.py` を使っている。
新しいものに切り替えるには、新しい表（または新しい DB）を作って入れ、`Test_system` 側の計算を `scripts/new_vocab.py` の方法に変える必要がある。
どちらも既存のものの変更に当たるので、許可が出てから行う。
