"""Produce the Japanese report and fixed-ratio sensitivity figure."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
T=HERE/'tables'
names={'reference_text':'先行テキストのみ（元のLLM）','text2':'比較用：テキスト2特徴LR',
       'audio3':'音声3特徴LRのみ','joint5':'特徴量連結（統合5特徴LR）',
       'existing_LR50':'比較用：テキストLR＋音声LR・50:50',
       'late_050':'元のテキスト判定＋音声LR・50:50','late_learned':'元のテキスト判定＋音声LR・学習側で比率選択'}

def read(n):
    return pd.read_csv(T/n)

def plot(m,exact):
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(10.3,4.2),layout='constrained',sharey=True)
    for n,ax in zip([28,32],axs):
        z=m[m.n_people.eq(n)]
        for i,(kind,g) in enumerate(z.groupby('text_variant')):
            a=g[g.model.str.match(r'late_\d{3}')].copy();a['x']=a.model.str[-3:].astype(int)
            lab={'model_original':'元のLLMの判定＋音声LR','threshold':'固定閾値＋音声LR','60_40':'6:4ルール＋音声LR'}[kind]
            ax.plot(a.x,a.correct/n*100,'o-',lw=2,ms=4,color=['#147d73','#b35232'][i],label=lab)
        g=z.drop_duplicates('model').set_index('model')
        ax.axhline(g.loc['joint5','accuracy']*100,ls='--',color='#514481',label='特徴量連結')
        ax.axhline(g.loc['audio3','accuracy']*100,ls=':',color='#2d486d',label='音声単独')
        ax.axvline(50,ls='-',color='#999',lw=.7)
        ax.set(title=f'{n}名'+('（主）' if n==28 else '（参考）'),xticks=range(0,101,20),xlabel='後段融合における音声の比率（%）')
        ax.grid(axis='y',alpha=.22)
    axs[0].set_ylabel('正解率（%）')
    axs[0].legend(loc='lower right',frameon=False,fontsize=8)
    fig.suptitle('後段融合：同じ被験者で比率を動かした感度分析'+('' if exact else '（数式版のみ）'))
    fig.supxlabel('50:50が事前固定の主比較。曲線から結果を見て比率を選んだ値は探索値。',fontsize=9)
    with (HERE/'fusion_ratio.png').open('xb') as p:fig.savefig(p,format='png',dpi=160)
    plt.close(fig)

def main():
    complete=(T/'original_metrics.csv').is_file()
    s=(T/'llm_session.json')
    j=json.loads(s.read_text()) if s.exists() else {}
    proxy=read('proxy_metrics.csv')
    lines=['# 統合型の比較：特徴量連結と後段融合','','2026-12-15 JST。探索的再分析。[事前条件](protocol.md)','','## 比較の意味','',
          '連結はテキスト2特徴と音声3特徴を同じロジスティック回帰（LR）に入力する。後段融合は、先行テキストの判定を変えずに音声を追加する。元のテキスト方式には確率がないため、6回答の低・中・高の票割合を求め、音声の予測確率と混ぜる。票割合は確率として校正されていない。',
          '', '50:50は事前固定。比率選択は評価する被験者を外した学習側だけで最適化し、内側の検証でも対象者を音声の学習から除いた。筆記ラベル、対象者、音声条件を揃えた。ただし同一データ上の探索であり、未知の参加者での一般化は未確認。']
    if complete:
        m=read('original_metrics.csv'); paired=read('original_paired.csv')
        lines+=['', '## 元のLLMを用いた結果','',f'設定済みの研究室のGPT-OSS 120Bで **{j.get("successes",0)}回答**を判定。通信エラー{j.get("errors",0)}件、形式解釈不能で「中」としたのは{j.get("format_fallback",0)}件。1回の結果でありモデル出力の揺れは未評価。','',
                  '| 方式 | 旧28名 正解 | 旧28名「中」 | 旧28名 Macro-F1 | 32名 正解 | 32名「中」 | 32名 Macro-F1 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        met=m.set_index(['n_people','model'])
        for k,name in names.items():
            a,b=[met.loc[(n,k)] for n in (28,32)]
            lines.append(f'| {name} | {a.correct}/28（{a.accuracy:.1%}） | {a.mid_correct}/{a.mid_true} | {a.macro_f1:.3f} | {b.correct}/32（{b.accuracy:.1%}） | {b.mid_correct}/{b.mid_true} | {b.macro_f1:.3f} |')
        lines+=['','### 被験者単位の比較','',
                  '| 人数 | 比較（右−左） | 改善／悪化 | 正解率差［95%区間］（ポイント） | BH q |',
                  '|---:|---|---:|---:|---:|']
        for row in paired.itertuples():
            lines.append(f'| {row.n_people} | {names[row.reference]} → {names[row.comparison]} | {row.improved}／{row.worsened} | {row.diff*100:+.1f}［{row.ci_low*100:+.1f}, {row.ci_high*100:+.1f}］ | {row.q:.4f} |')
        lines+=['','信頼区間は、各被験者で得た2方式の正誤をセットで再抽出した区間。設定探索や学習fold間依存、LLMの再実行の揺れを含むわけではない。',
                 '', '[全指標](tables/original_metrics.csv)・[混同行列](tables/original_confusion.csv)・[被験者別](tables/original_predictions.csv)・[対応比較](tables/original_paired.csv)・[比率選択結果](tables/original_selected_weights.csv)']
    else:
        m=proxy
        lines+=['','## 実行制約','','元のLLMの192回答が揃わなかったため、元方式の成績は示さない。下の数式版は代替の感度分析であり、同じ方式ではない。']
    lines+=['','## 数式版は補足','',
            '| テキスト側の数式 | 旧28名：後段50:50／学習側選択 | 32名：後段50:50／学習側選択 |',
            '|---|---:|---:|']
    pp=proxy.set_index(['text_variant','n_people','model'])
    for v,nm in [('threshold','固定閾値'),('60_40','文章と語彙の6:4')]:
        a=[pp.loc[(v,n,k),'correct'] for n in (28,32) for k in ('late_050','late_learned')]
        lines.append(f'| {nm} | {a[0]}/28／{a[1]}/28 | {a[2]}/32／{a[3]}/32 |')
    lines+=['','[数式版の全指標](tables/proxy_metrics.csv)｜[比率の感度分析](fusion_ratio.png)',
             '', '## 研究での位置付け','',
             '先行研究が元のテキスト方式のみであれば、その方式を単独で再現し、同じテキスト判定を固定したまま音声を足す後段融合との比較が、音声の追加価値を最も直接に確かめる。連結は性能候補として別軸に置く。連結の効果自体を公平に見るときは、同じLR・同じ集約のテキストのみ／音声のみ／連結を並べる。',
             '', '未知の新規被験者に適用する前に方式と重みを固定し、全体、各クラス、「中」の再現率と適合率、改善／悪化人数を確認する。音声のみと比べて上回らない場合、「テキストと音声が相互補完した」とは言い切らず、先行テキストとの成績差と、音声に対するテキストの上乗せ効果を区別する。','']
    plot(m,complete)
    with (HERE/'report.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))

if __name__=='__main__':main()
