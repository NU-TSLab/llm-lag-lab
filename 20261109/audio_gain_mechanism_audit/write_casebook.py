"""Generate exhaustive changed-case explanations from saved exact calculations."""
from pathlib import Path
import pandas as pd
OUT=Path(__file__).resolve().parent
NAMES={'response_onset_latency_seconds':'補正後発声待ち時間','continuous_speech_mean_seconds':'補正後連続発話時間','internal_speech_ratio':'補正後内部発話割合'}
def main():
    p=pd.read_csv(OUT/'participant_explanations.csv');ans=pd.read_csv(OUT/'answer_explanations_with_raw_context.csv');omit=pd.read_csv(OUT/'leave_one_answer_out.csv')
    lines=['# 改善・悪化した全ケースのモデル内説明','',
        '対象は現行エネルギーVADの固定LR仕様。分割別に、テキストと統合で正解／不正解が変わった全21ケースを掲載する。同じ人でも学習集団が違えば予測は変わる。',
        '', '「参照」は統合モデルを再学習せず、標準化音声値のみ学習側中央値へ置いたもの。音声なしで学習したテキストモデルとは違う。',
        '各寄与は「正解クラスの確率−実際の統合で最も強い誤クラスの確率」の差に対するexact Shapley値。正値はその対比で正解側、負値は誤クラス側。3クラスなので、一つの対比での負寄与だけから最終判定を推測しない。',
        '心理的原因ではなく固定モデル内の基準値置換による計算説明。入力中央値・特徴相関に依存する。時刻を聴いて全件再確認した結果ではない。','']
    for r in p[p.group.isin(['rescued','harmed'])].itertuples():
        g=ans[(ans.evaluation==r.evaluation)&(ans.participant_id==r.participant_id)].sort_values('fusion_weight',ascending=False)
        top=g.iloc[0];o=omit[(omit.evaluation==r.evaluation)&(omit.participant_id==r.participant_id)]
        changed=o[o.fusion_flip].question_omitted.tolist()
        lines += [f'## {r.evaluation} / {r.participant_id} / '+('改善' if r.group=='rescued' else '悪化'),'',
            f'- 正解：{r.truth}。テキスト：{r.text} → 統合：{r.fusion}。中央値音声参照：{r.median_audio_reference_prediction}。',
            f'- テキスト確率（低・中・高）：{r.p_text_low:.3f}, {r.p_text_mid:.3f}, {r.p_text_high:.3f}。統合：{r.p_fusion_low:.3f}, {r.p_fusion_mid:.3f}, {r.p_fusion_high:.3f}。',
            f'- 比較する誤クラス：{r.rival_class}。元テキスト→中央値参照の差：{r.refit_and_reference_shift:+.4f}。中央値参照→実音声の差：{r.direct_audio_margin_shift:+.4f}。']
        for f,name in NAMES.items():lines.append(f'- {name}の寄与：{getattr(r,"shap_"+f):+.4f}。')
        if r.group=='rescued':
            lines.append('- この参照では、実際の音声値がなければ正解にならなかった。' if r.audio_values_necessary_for_rescue else '- この参照では、音声値を中央値に置いても正解した。テキスト側の係数・切片の再学習も改善に関係しており、音声値だけが救ったと説明しない。')
        elif r.direct_audio_overturns_correct_reference:
            lines.append('- 中央値音声参照では正解だったため、実際の音声値が固定統合モデルの正解を覆した。')
        else:lines.append('- 中央値音声参照の時点でも誤分類。音声値の影響だけでなく再学習側の変化も確認が必要。')
        lines += [f'- 最大重みの回答：{top.question_id}、{top.fusion_weight*100:.1f}%。1回答除外で最終クラスが変わる設問：'+(', '.join(changed) if changed else 'なし')+'。',
            f'- 上記最大重み回答の実活動時間：{top.detected_activity_seconds:.2f}秒、録音長：{top.duration_seconds:.2f}秒、内部発話割合：{top.raw_internal_speech_ratio*100:.1f}%。',
            f'- 最大重み回答の既存AI暫定内容評価：{top.content_label}（{top.reason}）。人間確定ラベルではなく、被験者総合点の代わりに採用していない。','']
    (OUT/'改善悪化_全ケース説明.md').write_text('\n'.join(lines),encoding='utf-8')
    assert len(p[p.group.isin(['rescued','harmed'])])==21
    print('21 changed cases documented.')
if __name__=='__main__':main()
