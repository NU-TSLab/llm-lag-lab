# 階層型DBへの音声特徴統合パイプライン

## 最終結果

`依頼.md` のステップ1～5を順番に実装・検証した。120音声から単語時刻と解釈可能な話し方特徴を抽出し、既存DBを変更しない統合スキーマと、情報漏洩を避けた後期融合・LOPO評価を作成した。

最終評価では、既存固定テキストが14/20（70%）、後期融合が9/20（45%）だった。音声追加による改善は確認できなかったため、現時点では既存固定テキストを推奨する。

## 工程

1. **ASR**：Whisper large-v3で120音声を書き起こし、Whisper時刻をGiNZA形態素単語へ集約した。
2. **特徴抽出**：フィラー、無音、応答遅延、発話速度、調音速度、反復、自己修正を数値化した。
3. **DB統合**：既存publicテーブルを変えない `audio_integration` サイドカースキーマ、投入CSV、ローダーを作成した。
4. **後期融合**：既存テキスト `p_T` と音声モデル `p_A` を重み付き結合し、設定を内側LOPOで選択した。
5. **評価**：参加者単位の外側LOPOを20回実施し、4方式を比較した。

## 主要成果物

- `README_step1.md`：ASR比較・単語時刻
- `README_step2.md`：特徴定義・120件検証
- `README_step3.md`：DB統合設計
- `README_step4.md`：後期融合・漏洩テスト
- `README_step5.md`：最終評価・考察
- `step1_asr_word_timestamps.py`
- `step2_extract_disfluency_features.py`
- `step3_audio_schema.sql`
- `step3_load_audio_features.py`
- `step4_late_fusion.py`
- `step5_evaluate_lopo.py`

## データ・変更制約

- 作業結果はすべて `20260803` 以下へ出力した。
- `audio_inputs`、`score.csv`、既存DBは読み取りだけに使用した。
- `Perovskite_hier_DB` の既存テーブル・データは変更していない。
- ステップ3のDBローダーはデフォルトでドライランであり、実DBへの適用は行っていない。
- 生音声、単語時刻アノテーション、生の音響埋め込みをDBへ格納しない設計とした。

## 再現順序

```bash
rakuten-env/bin/python 20260803/audio_pipeline/step1_asr_word_timestamps.py \
  --input-dir audio_inputs \
  --output-dir 20260803/audio_pipeline/step1_outputs_large_v3 \
  --model large-v3 --skip-existing

rakuten-env/bin/python 20260803/audio_pipeline/step2_extract_disfluency_features.py \
  --wav-dir audio_inputs \
  --timestamps-dir 20260803/audio_pipeline/step1_outputs_large_v3 \
  --output-dir 20260803/audio_pipeline/step2_outputs

rakuten-env/bin/python 20260803/audio_pipeline/step3_prepare_db_import.py
rakuten-env/bin/python 20260803/audio_pipeline/step3_load_audio_features.py
rakuten-env/bin/python 20260803/audio_pipeline/step4_late_fusion.py
rakuten-env/bin/python 20260803/audio_pipeline/step5_evaluate_lopo.py
```

## 参考文献・実装根拠

- OpenAI Whisper word timestamps: https://github.com/openai/whisper/blob/main/whisper/transcribe.py
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- WhisperX Japanese alignment: https://github.com/m-bain/whisperX/blob/main/whisperx/alignment.py
- Cucchiarini et al. (1998), automatic L2 fluency assessment: https://www.isca-archive.org/icslp_1998/cucchiarini98c_icslp.html
- Bhat et al. (2010), signal-level fluency measurement: https://www.isca-archive.org/l2ws_2010/bhat10_l2ws.html
- Connected Speech Analysis Protocol: https://pmc.ncbi.nlm.nih.gov/articles/PMC11119743/
