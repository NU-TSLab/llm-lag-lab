"""Record actual review duration and validate literature artifacts; no model inference."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import Counter
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parent
START = datetime(2026, 11, 5, 11, 14, 55, tzinfo=timezone.utc)


def main():
    end = datetime.now(timezone.utc)
    elapsed = (end - START).total_seconds()
    if elapsed < 3600:
        raise RuntimeError("The user requested at least one hour; do not finalize early")
    done = ROOT / "metadata_completed.json"
    if not done.exists():
        raise RuntimeError("The public metadata collection has not finished")
    for filename in ("調査ログ.md", "review_completion.json"):
        if (ROOT / filename).exists():
            raise FileExistsError(f"Refusing to overwrite {filename}")

    papers = list(csv.DictReader((ROOT / "文献比較.csv").open(encoding="utf-8")))
    assert len(papers) == len({p["id"] for p in papers})
    assert not any(None in p for p in papers)
    records = [json.loads(line) for line in
               (ROOT / "public_metadata_screening.jsonl").read_text(encoding="utf-8").splitlines()]
    doi = {item["DOI"].lower() for record in records
           for item in record.get("items", []) if item.get("DOI")}
    candidate_entries = sum(len(r.get("items", [])) for r in records)
    artifacts = ["文献調査_課題打開策と検証計画.md", "文献比較.csv",
                 "まず試す検証_実施順.md", "調査メモ_根拠と未確認事項.md"]
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in artifacts}
    output = dict(start_utc=START.isoformat(), end_utc=end.isoformat(),
                  elapsed_seconds=elapsed, elapsed_minutes=elapsed / 60,
                  selected_literature_count=len(papers),
                  public_metadata_queries=len(records),
                  public_metadata_success=sum(r.get("status") == "ok" for r in records),
                  candidate_entries=candidate_entries, unique_doi_candidates=len(doi),
                  downloaded_public_pdfs=len(list((ROOT / "public_papers").glob("*.pdf"))),
                  newly_run_classification_experiments=0,
                  source_access_levels=dict(Counter(p["access_checked"] for p in papers)),
                  sha256=hashes)
    jst = timezone(timedelta(hours=9))
    log = f"""# 文献調査ログ

## 実際の経過時間

- 開始：{START.astimezone(jst).strftime('%Y-%m-%d %H:%M:%S JST')}
- 終了記録：{end.astimezone(jst).strftime('%Y-%m-%d %H:%M:%S JST')}
- 経過：{elapsed / 60:.1f}分。開始と終了の時計から算出し、60分未満ではこのログを生成しない。

## 確認した内容

1. 既存の28名LOPO、旧20名→追加8名、基準補正、切替方式、埋め込み等の実装・報告を読み、既に試した方法との重複を点検した。
2. 古典的な知識・確信と発話の研究、および2025～2026年の音声評価、融合、表形式基盤モデル、採点基準の研究を一次資料で調べた。
3. 選定文献{len(papers)}件を比較表へ整理した。本文の方法・限界を確認したものと、抄録までのものを区別した。全件を全文精読したという意味ではない。
4. 公開原著PDF{output['downloaded_public_pdfs']}件を保存した。スキャン原著は画像でも該当頁を確認した。
5. 既存環境のGPU・パッケージを読み取り確認し、提案手法の導入上の制約を記載した。
6. 報告書と、最初に試す検証の短い実施案を作成した。

## 公開書誌の補助検索

- Crossref検索：{len(records)}クエリ、成功{output['public_metadata_success']}件。
- 取得候補：延べ{candidate_entries}件、異なるDOI {len(doi)}件。
- 候補収集は読解と並行して約1分間隔で実行。検索文と返却結果はJSONLに保存。
- 広い検索では無関係な候補も含む。候補数は精読数・適合論文数ではない。
- 調査日より後の出版を避ける日付フィルタを使用。最終的な適用判断は一次本文・公式資料を優先した。

## 行っていないこと

- 新提案による特徴抽出・学習・精度検証は実行していない。既存精度を新方式の成績と呼んでいない。
- パッケージ導入・モデル重みの取得・既存研究コードの変更は行っていない。
- 個人の音声・回答・氏名・得点は外部サービスに送っていない。通信は公開文献・公開コード・公開書誌の検索取得のみ。
- 体系的レビューの網羅性や、本データでの改善、最適性を保証する調査ではない。

## 読む順番

1. `まず試す検証_実施順.md`
2. `文献調査_課題打開策と検証計画.md`
3. `文献比較.csv`

機械可読の件数・時刻・成果物ハッシュは`review_completion.json`へ保存。
"""
    (ROOT / "調査ログ.md").write_text(log, encoding="utf-8")
    (ROOT / "review_completion.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items()
                      if k not in ("source_access_levels", "sha256")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
