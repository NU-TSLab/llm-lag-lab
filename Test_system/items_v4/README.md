# items_v4：テスト問題 traffic-v4（2026-11-17）

- 狙い：推定なし条件（専門的な回答）の参加者が、易しい言葉で問う「低」「中」の問題でも正答できないか（仮説 b）を見る
- 設計：内容 4 区分（背景・目的／方法／結果／考察）× 理解度 3 段階（低・中・高）= 1 回 12 問。テスト1 = A 版、テスト2 = B 版（平行版）、全員同じ問題
- 文の体裁：低 = 専門語なし、中 = 専門語に（ ）で易しい説明、高 = 専門語を説明なしで使う
- ファイル
  - items_src.py：原稿（v4.2）。items_src_v4_0.py：初稿
  - build_items.py → test_items_traffic_v4.json（config_v3.json が読む）
  - review_items.py：添削（体裁・実験と同じ理解度推定・LLM が論文を読んで解く・常識だけで解く・批評）→ review/*.json
  - summarize_review.py：添削結果のまとめ（review/summary_v4.0.txt = 初稿、summary_v4.2_final.txt = 確定版）
  - make_item_list.py → item_list_v4.md（人が読む一覧）
