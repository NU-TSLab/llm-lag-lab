# 人工音声生成・別PC移行パッケージ

このパッケージは、人手監査済みの合成回答から人工音声を生成するための入力一式である。

## 主要入力

- `gemini_synthetic_learners_audited_final.json`: 人手監査・再監査を反映した90回答
- `question_spec_q1_q6.md`: q1～q6の質問、参考回答、必須概念、判定基準
- `第1段階_研究条件固定仕様書.md`: 研究目的、データ分割、品質条件、評価条件
- `stage1_config_draft.yaml`: 機械可読な研究条件案
- `human_audit_18.md`: 90回答中18件（20%）の層化人手監査記録
- `human_audit_regenerated_4.md`: 不採用4件の再生成・再監査記録

## 利用上の注意

- 合成音声であり、実在被験者の音声ではない。
- `gemini_synthetic_learners_audited_final.json`を音声生成の正本とする。
- 元回答は上書きせず、生成音声とmanifestを新しいサブフォルダへ保存する。
- 実在被験者の声をクローンしない。
- `SHA256SUMS.txt`で移動後のファイル破損を確認する。

## 移動後の確認例

Linux/macOS:

```bash
sha256sum -c SHA256SUMS.txt
```

ZIPを展開したフォルダを作業対象としてCodexへ指定する。
