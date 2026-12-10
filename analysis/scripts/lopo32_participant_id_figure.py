"""Render the verified 32-person ID key without publishing it in shared figures."""
import ast
import json
import os
from pathlib import Path

import openpyxl

from lopo32_new_features import OUT, PEOPLE, ROOT, sha


def load_key():
    archive=ROOT/'20261023/oral_answer_paper_proxy/evaluate.py'
    tree=ast.parse(archive.read_text(encoding='utf-8'))
    keys={t.id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
          for t in n.targets if isinstance(t,ast.Name) and t.id in ('WORKBOOK_NAMES','RAW_IDS')}
    idmap=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text(encoding='utf-8'))
    lookup={idmap[r]:n for n,r in zip(keys['WORKBOOK_NAMES'],keys['RAW_IDS'],strict=True)}
    assert len(lookup)==28 and set(lookup).isdisjoint(PEOPLE)
    lookup.update({k:name for k,(name,_) in PEOPLE.items()})
    source=ROOT/'テスト採点.xlsx'; original=sha(source)
    w=openpyxl.load_workbook(source,read_only=True,data_only=True)
    try:
        names=[str(r[0]) for r in w['★考慮無し'].iter_rows(min_row=3,values_only=True) if r[0] is not None]
    finally:
        w.close()
    assert len(names)==len(lookup)==32 and set(lookup.values())==set(names)
    assert sorted(lookup)==[f'P{i:03d}' for i in range(1,33)] and sha(source)==original
    return sorted(lookup.items())


def main():
    key=load_key()
    folder=OUT/'private/participant_lookup'
    folder.mkdir(mode=0o700,exist_ok=False)
    os.environ['MPLCONFIGDIR']=str(folder/'.matplotlib')
    from lopo32_figures import plot_style
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    plot_style()
    fig,ax=plt.subplots(figsize=(10.5,9.4));ax.set_position([.064,.048,.872,.904]);ax.set_axis_off()
    ax.set(xlim=(0,1),ylim=(0,1))
    dark='#133b49'; muted='#496573'; line='#dae4e7'
    ax.text(0,.975,'被験者番号と氏名の対応表',fontsize=23,fontweight='bold',color=dark,va='center')
    ax.text(0,.923,'32名（従来28名＋新規4名）｜氏名は「テスト採点.xlsx」の被験者欄の表記',fontsize=10.5,color=muted,va='center')
    lefts=(0,.535); block=.465; split=.145; h=.0485; top=.865
    for k,left in enumerate(lefts):
        ax.add_patch(Rectangle((left,top-h),block,h,facecolor='#244b5a',edgecolor='none'))
        ax.text(left+.023,top-h/2,'番号',fontsize=12,fontweight='bold',color='white',va='center')
        ax.text(left+split+.023,top-h/2,'氏名（採点表の表記）',fontsize=12,fontweight='bold',color='white',va='center')
        for i,(pid,name) in enumerate(key[k*16:(k+1)*16]):
            bottom=top-(i+2)*h; new=(k*16+i)>=28
            ax.add_patch(Rectangle((left,bottom),block,h,facecolor='#e9f3f8' if new else ('#f6f9fa' if i%2==0 else '#ffffff'),edgecolor=line,linewidth=.65))
            ax.plot([left+split,left+split],[bottom,bottom+h],color=line,linewidth=.65)
            ax.text(left+.023,bottom+h/2,pid,color=dark,fontweight='bold',fontsize=11,va='center')
            ax.text(left+split+.023,bottom+h/2,name,color=dark,fontsize=12,va='center')
    ax.text(0,-.001,'青地：新規4名（P029〜P032）　｜　個人情報を含む研究用資料・外部共有不可',color=muted,fontsize=10,va='top')
    dest=folder/'被験者番号と氏名の対応表.png'
    with dest.open('xb') as f:
        os.fchmod(f.fileno(),0o600)
        fig.savefig(f,format='png',dpi=185,facecolor='white')
    plt.close(fig)
    with Image.open(dest) as im:
        print(f'{len(key)} IDs checked; {im.width}×{im.height}; {dest}')
        im.verify()


if __name__=='__main__':main()
