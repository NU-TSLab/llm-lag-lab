# KISTEC 第1段階

KISTECを内部研究データへ直接混ぜず、`external_auxiliary` スキーマに分離して管理する。

- 対象DB: `Perovskite_tree_db_audio_20260810`
- 既存の `hierarchy_nodes` と `audio_embedding_rag` は変更しない
- 現段階では公開概要と利用方針だけを登録する
- 登録フォームとパスワードが必要なコーパス本体は自動取得しない
- TA/TDを内部の低・中・高へ直接変換しない

コーパス本体を正規に取得した後の第2段階で、話者・課題・回答・スコア・発話タグを
この構造へロードする。派生元話者を維持し、話者単位で評価分離できる設計である。

```bash
cd /home/ts-lab/LLM/LLM_Main
rakuten-env/bin/python 20260825/kistec_stage1/apply_stage1.py
```
