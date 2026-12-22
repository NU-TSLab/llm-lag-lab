from run import H,K,names,np,pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','pdf.fonttype':42,'axes.unicode_minus':False,'font.size':12})
df=pd.read_csv(H/'tables/impact.csv').set_index(['mode','added'])
fig,ax=plt.subplots(figsize=(11.4,6.4))
fig.subplots_adjust(left=.255,right=.98,top=.78,bottom=.18)
fig.text(.04,.925,'他の音声特徴に1つ加えたとき、正解者は何人増えたか',weight='bold',fontsize=20,color='#122f49')
fig.text(.04,.858,'32名の探索的LOPO   ｜   各特徴につき、残り8特徴から作った255組への追加前後を比較',color='#415a71')
order='LTWHRSDGP'
y=np.arange(9)
for j,(mode,title,col) in enumerate([('audio','音声のみ','#1166a2'),('fusion80','統合（音声80%・テキスト20%）','#ce570f')]):
    vals=[df.loc[(mode,ch),'mean'] for ch in order]
    z=y-.18+j*.36
    ax.barh(z,vals,.32,label=title,color=col)
    for t,v in zip(z,vals):
        ax.text(v+(.09 if v>=0 else -.09),t,format(v,'+.2f') if abs(v)>=.005 else '≈0',va='center',ha='left' if v>=0 else 'right',fontsize=10,color=col)
ax.axvline(0,color='#415a71',linewidth=.9)
ax.set(yticks=y,yticklabels=[names[ch] for ch in order],xticks=range(-1,7),xlim=(-1.35,6.8),ylim=(8.6,-.6))
ax.legend(loc='lower right',frameon=False)
ax.set_axisbelow(True)
ax.grid(axis='x',color='#dbe4ec')
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0,pad=8)
ax.set_xlabel('正解人数の平均変化（人）',labelpad=5)
fig.text(.04,.025,'左ほど減少、右ほど増加。各組み合わせは同じ32名を使用しており、独立した追試ではない。',fontsize=10,color='#415a71')
for ext in ['png','pdf']:
    with (H/'figures'/('impact.'+ext)).open('xb') as f:fig.savefig(f,format=ext,dpi=260)

