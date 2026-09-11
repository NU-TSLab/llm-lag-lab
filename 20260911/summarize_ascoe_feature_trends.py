from pathlib import Path
import pandas as pd

BASE = Path(__file__).parent / "ascoe_feature_analysis"
df = pd.read_csv(BASE / "ascoe_audio_features_per_response.csv")

KEYS = [
    "duration_seconds", "speech_duration_seconds", "speech_ratio", "silence_ratio",
    "pause_over_0_5_count", "pause_over_0_5_per_minute", "transcript_characters",
    "transcript_chars_per_speech_second", "rms_mean", "f0_hz_mean", "f0_hz_std",
    "voiced_frame_ratio", "spectral_centroid_hz_mean", "spectral_bandwidth_hz_mean",
    "spectral_flatness_mean", "zero_crossing_rate_mean",
]


def compact(group, filename):
    out = df.groupby(group)[KEYS].agg(["count", "mean", "std", "median"])
    out.columns = [f"{name}_{stat}" for name, stat in out.columns]
    out.reset_index().to_csv(BASE / filename, index=False, encoding="utf-8-sig")
    return out


participant = compact("participant_id", "ascoe_key_features_by_participant.csv")
qtype = compact("question_type", "ascoe_key_features_by_question_type.csv")

effects = pd.read_csv(BASE / "ascoe_group_effect_sizes.csv")
qeff = effects.set_index("feature")["question_type_eta_squared"]
peff = effects.set_index("feature")["participant_eta_squared"]

qmeans = df.groupby("question_type")[KEYS].mean()

def f(v, n=2):
    return "算出不可" if pd.isna(v) else f"{v:.{n}f}"

rows = []
for q, r in qmeans.iterrows():
    rows.append(
        f"| {q} | {int((df.question_type == q).sum())} | {f(r.duration_seconds)} | "
        f"{f(r.speech_duration_seconds)} | {f(r.speech_ratio, 3)} | "
        f"{f(r.pause_over_0_5_per_minute)} | {f(r.transcript_characters, 1)} | "
        f"{f(r.transcript_chars_per_speech_second)} | {f(r.f0_hz_mean, 1)} |"
    )

rank_lines = []
for feature in ["duration_seconds", "speech_ratio", "pause_over_0_5_per_minute",
                "transcript_chars_per_speech_second", "f0_hz_mean", "rms_mean"]:
    g = df.groupby("participant_id")[feature].mean().sort_values()
    rank_lines.append(
        f"- `{feature}`: 最小 {g.index[0]}={f(g.iloc[0], 3)}、最大 {g.index[-1]}={f(g.iloc[-1], 3)}、"
        f"話者効果 η²={f(peff.get(feature), 3)}"
    )

topq = qeff.sort_values(ascending=False).head(8)
topq_lines = [f"- `{k}`: η²={v:.3f}" for k, v in topq.items()]

missing = int(df.isna().sum().sum())
report = f"""# ASCOE包括音声特徴量・被験者別／質問種類別傾向報告

## 実施概要

- 対象: ASCOE日本語母語話者の音声 **185件、18名、質問種類A～E、計{df.duration_seconds.sum()/3600:.2f}時間**
- 全185件で抽出成功、重複ID 0件。1件ごとのCSVは **255列（識別情報8列＋数値特徴247列）**。
- 解析時のみ16 kHz・モノラルへ変換し、元音声と文字起こしは変更していない。
- 抽出対象: 長さ、発話・無音、ポーズ、文字数に対する発話速度、音量、ゼロ交差率、基本周波数、スペクトル、MFCC 1～13、その一次差分、および各種統計量。
- 欠損セル総数: {missing}。無音等で定義不能な値がある場合のみ欠損になる設計。

## 質問種類別の主要傾向

| 種類 | 件数 | 長さ(秒) | 発話時間(秒) | 発話率 | 0.5秒超ポーズ/分 | 文字数 | 文字/発話秒 | 平均F0(Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

質問種類による差が最も大きかった特徴（η²、記述的な群間効果量）は次の通り。

{chr(10).join(topq_lines)}

最も明瞭なのは、音色よりも **回答の長さ・発話量・ポーズ回数** の違いである。質問種類は発話をどれほど長く引き出すかに関係している可能性がある。一方、質問文そのもの、難易度、回答者構成が同時に異なるため、質問種類だけが原因とは断定できない。

## 被験者別の主要傾向

{chr(10).join(rank_lines)}

MFCC、スペクトル帯域、声の有無などでは話者効果が非常に大きく、最大η²は **{peff.max():.3f}** だった。これは声質、声の高さ、マイク距離、録音環境等の個人差を強く含むことを示す。したがって、これらを理解度分類へ使う場合は、同一人物の音声が学習・評価へまたがらない **話者独立分割（LOPO等）** と学習データだけで行う正規化が必要である。

## 解釈上の注意

- 本結果は特徴の記述統計であり、理解度ラベルとの関連や因果関係を証明するものではない。
- η²は同じデータ上の探索的指標で、検定の多重性も未補正。特徴選択の候補として利用し、独立データで確認する。
- A～Eの件数は36～38件で概ね均衡しているが、被験者・設問・質問種類が交絡し得る。混合効果モデル（被験者をランダム効果、質問種類を固定効果）による追試が望ましい。
- `transcript_*` は音響特徴ではなく、対応する文字起こしから求めた補助的な発話量指標。純粋な音声分類では除外する。

## 出力物

- `ascoe_audio_features_per_response.csv`: 185回答それぞれの全特徴
- `ascoe_audio_features_by_participant.csv`: 被験者別の全特徴集計
- `ascoe_audio_features_by_question_type.csv`: 質問種類A～E別の全特徴集計
- `ascoe_audio_features_by_question_id.csv`: 個別設問別の全特徴集計
- `ascoe_key_features_by_participant.csv`: 被験者別の主要特徴（閲覧用）
- `ascoe_key_features_by_question_type.csv`: 質問種類別の主要特徴（閲覧用）
- `ascoe_group_effect_sizes.csv`: 被験者・質問種類・個別設問によるη²
- `ascoe_audio_feature_summary.json`: 件数、エラー、上位効果の機械可読要約

## 結論

ASCOEには、質問種類ごとに主として回答時間・発話時間・ポーズ数の違いがあり、被験者ごとにはそれ以上に音色・声質・録音条件由来と考えられる大きな差がある。理解度推定に利用する際は、話者差を学習してしまわない評価設計を最優先し、時間・ポーズ系特徴が独立話者でも有効かを確認する必要がある。
"""
(BASE / "20260911_ASCOE包括音声特徴量・話者質問別傾向報告.md").write_text(report, encoding="utf-8")

