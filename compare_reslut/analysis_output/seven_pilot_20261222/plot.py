from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
src = folder.parent / "report_assets_20261216" / "各特徴の相関.csv"
labels = dict(onset="発声待ち時間", run_mean="平均連続発話時間",
              pause_mean="平均ポーズ長", pause_total="ポーズ時間の合計",
              ratio="内部発話割合", whole_ratio="録音全体の発話割合",
              long_pauses_per_min="0.5秒以上のポーズ回数／分")
with src.open(encoding="utf-8-sig") as f:
    data = {r["feature"]:float(r["rho"]) for r in csv.DictReader(f) if r["n"]=="10"}
plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":15,"pdf.fonttype":42})
ink,neg,pos="#132D46","#B34C19","#0967A4"
fig,ax=plt.subplots(figsize=(13,7.2))
fig.subplots_adjust(left=.296,right=.974,bottom=.16,top=.79)
fig.text(.034,.91,"資料の表現条件と7つの音声特徴の相関",color=ink,weight="bold",fontsize=22)
fig.text(.968,.915,"予備実験  ｜  10名・140回答",color=ink,ha="right",fontsize=14)
for x,c,title in [(-.53,neg,"−  専門条件で大きい"),(.53,pos,"＋  平易条件で大きい")]:
    ax.text(x,1.04,title,ha="center",va="bottom",color=c,fontsize=15,weight="bold",transform=ax.get_xaxis_transform())
for i,k in enumerate(labels):
    v=data[k]
    color=pos if v>0 else neg
    ax.barh(i,v,height=.56,color=color)
    ax.text(v+(.025 if v>0 else -.025),i,f"{v:+.3f}".replace("-","−"),color=color,va="center",
            ha="left" if v>0 else "right",fontsize=15,weight="bold",fontfamily="DejaVu Sans")
ax.set(xlim=(-1.11,1.11),ylim=(6.55,-.55),yticks=range(7),yticklabels=list(labels.values()))
ax.set_xticks([-1,-.75,-.5,-.25,0,.25,.5,.75,1],["−1","−0.75","−0.50","−0.25","0","0.25","0.50","0.75","1"])
ax.tick_params(axis="x",colors="#3B5265",length=0,pad=7,labelsize=12)
ax.tick_params(axis="y",colors=ink,length=0,pad=4)
ax.set_axisbelow(True)
ax.grid(axis="x",color="#DAE2EA",linewidth=.8)
ax.axvline(0,color="#40576D",lw=1.4)
ax.set_xlabel("Spearmanの順位相関係数  ρ",labelpad=9,color=ink,fontsize=14)
for s in ax.spines.values():s.set_visible(False)
for ext in ("png","pdf"):
    with (folder / ("表現条件と音声7特徴の相関_10名."+ext)).open("xb") as f:
        fig.savefig(f,format=ext,dpi=360)
