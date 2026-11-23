"""Extract empirical subject error frequencies from all paired saved holdouts."""
from pathlib import Path
import sys,json,hashlib
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter
HERE=Path(__file__).resolve().parent;SOURCE=HERE.parent
LABELS=['低','中','高'];SCOPES=['train22_test6','train25_test3','train27_test1'];SN=['22名学習6名評価','25名学習3名評価','27名学習1名評価']
def writecsv(name,df):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:df.to_csv(f,index=False)
def name(m):
    if m=='text':return 'テキストのみ'
    family,sub=m.split('_');return ('音声のみ ' if family=='audio' else '統合 ')+'+'.join('ABC'[int(i)] for i in sub)
def main():
    paths=[SOURCE/'participant_results.csv',SOURCE/'participant_labels.csv',*[SOURCE/f'{sc}_predictions.npz' for sc in SCOPES]]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    labels=pd.read_csv(paths[1]).set_index('participant_id');saved=pd.read_csv(paths[0]);rows=[];models=[]
    for scope,slab in zip(SCOPES,SN):
        z=np.load(SOURCE/f'{scope}_predictions.npz');schemes=list(z['schemes']);k=schemes.index('weighted_all28');models=list(z['models']);truth=z['truth'][:,k];probs=z['probabilities'][:,k];tests=z['test_people'];ids=list(z['person_ids'])
        for j,m in enumerate(models):
            pred=probs[:,j].argmax(-1)
            for i,pid in enumerate(ids):
                mask=tests==i;y=truth[mask];p=pred[mask];n=int(mask.sum());assert n>0 and len(set(y))==1
                true=int(y[0]);assert LABELS[true]==labels.loc[pid,'weighted_label'];wrong=p!=y;err=int(wrong.sum());cc=np.bincount(p,minlength=3)
                wrongcounts=cc.copy();wrongcounts[true]=0;maximum=int(wrongcounts.max());directions='・'.join(LABELS[t] for t in np.flatnonzero(wrongcounts==maximum)) if maximum else 'なし'
                ref=saved[(saved.scope==scope)&(saved.scheme=='weighted_all28')&(saved.model==m)&(saved.participant_id==pid)].iloc[0]
                assert n==ref.evaluations and np.isclose(err/n,1-ref.accuracy)
                assert cc.tolist()==[ref.predicted_low,ref.predicted_mid,ref.predicted_high]
                rows.append(dict(評価条件=slab,scope=scope,モデル=name(m),model=m,被験者=pid,正解=LABELS[true],再採点点数=labels.loc[pid,'weighted_score'],
                                 評価回数=n,誤分類回数=err,誤分類率=err/n,誤分類率百分率=100*err/n,主な誤分類先=directions,
                                 低への推定回数=int(cc[0]),中への推定回数=int(cc[1]),高への推定回数=int(cc[2])))
    d=pd.DataFrame(rows);assert len(d)==1260
    writecsv('被験者別誤分類率_全15条件.csv',d)
    writecsv('誤分類があった被験者_全条件.csv',d[d['誤分類回数']>0].sort_values(['scope','model','誤分類率'],ascending=[True,True,False]))
    wb=Workbook();info=wb.active;info.title='読み方'
    notes=[['全15条件の被験者別誤分類率'],['対象','前回と同じ再採点後3分類 weighted_all28。通常採点とは正解が異なる。'],
           ['A','発声待ち時間'],['B','平均連続発話時間'],['C','内部発話割合'],
           ['誤分類率','誤分類回数 ÷ 本人が評価対象になった回数。モデル出力の確信度ではない。'],
           ['22名6名と25名3名','各1000分割。本人が評価対象になった回数は人ごとに異なる。'],
           ['27名1名','各人1回だけ。0%か100%はこの1回の正誤であり、未知データの失敗確率ではない。'],
           ['繰返し','同じ28名を繰り返し評価しており、分割同士は独立ではない。'],
           ['採点','全28名から定めた既存配点を固定した探索結果。個人IDで判定を補正していない。'],
           ['全条件','音声7組合せ、統合7組合せ、テキストのみ。各試行で同じ学習評価分割。']]
    for row in notes:info.append(row)
    info.column_dimensions['A'].width=24;info.column_dimensions['B'].width=110
    for row in info:
        for cell in row:cell.alignment=Alignment(wrap_text=True,vertical='top')
        info.row_dimensions[row[0].row].height=32
    for scope,slab in zip(SCOPES,SN):
        g=d[d.scope==scope];short=slab.replace('名学習','対').replace('名評価','')
        for mode in ['率','回数','誤分類先']:
            sh=wb.create_sheet(short+'_'+mode);sh.append([slab+' 被験者別誤分類'+mode]);sh.append(['A=発声待ち時間 B=平均連続発話時間 C=内部発話割合。27対1は1人1回の正誤。'])
            sh.merge_cells(start_row=1,start_column=1,end_row=1,end_column=18);sh.merge_cells(start_row=2,start_column=1,end_row=2,end_column=18)
            sh.append(['被験者','正解','評価回数']+[name(m) for m in models])
            for pid in sorted(labels.index):
                p=g[g['被験者']==pid].set_index('model');n=int(p.iloc[0]['評価回数']);col={'率':'誤分類率','回数':'誤分類回数','誤分類先':'主な誤分類先'}[mode]
                sh.append([pid,labels.loc[pid,'weighted_label'],n]+[p.loc[m,col] for m in models])
            sh.freeze_panes='D4';sh.auto_filter.ref=f'A3:R31'
            for c in range(1,19):sh.column_dimensions[get_column_letter(c)].width=13 if c>3 else 11
            for cell in sh[3]:cell.fill=PatternFill('solid',fgColor='234E70');cell.font=Font(color='FFFFFF',bold=True);cell.alignment=Alignment(wrap_text=True,horizontal='center')
            sh.row_dimensions[3].height=42
            if mode=='率':
                for row in sh.iter_rows(min_row=4,min_col=4):
                    for c in row:c.number_format='0.0%'
                sh.conditional_formatting.add('D4:R31',ColorScaleRule(start_type='num',start_value=0,start_color='E2F0D9',mid_type='num',mid_value=.5,mid_color='FFF2CC',end_type='num',end_value=1,end_color='F8CBAD'))
        wide=g.pivot(index='被験者',columns='model',values='誤分類率').reindex(columns=models).rename(columns=name)
        writecsv(f'{short}_誤分類率一覧.csv',wide.reset_index())
    details=wb.create_sheet('全条件詳細');details.append(d.columns.tolist())
    for row in d.itertuples(index=False,name=None):details.append(list(row))
    details.freeze_panes='A2';details.auto_filter.ref=details.dimensions
    with (HERE/'被験者別誤分類率_全組合せ.xlsx').open('xb') as f:wb.save(f)
    # Useful extracts, without pooling fundamentally different models into one error probability.
    selected=d[d.model.isin(['text','audio_0','fusion_01','fusion_012'])]
    writecsv('代表4条件_被験者別一覧.csv',selected)
    # All wrong subjects from27/1, preserving the one-trial interpretation.
    loo=d[d.scope=='train27_test1'];out=[]
    for m in models:
        z=loo[(loo.model==m)&(loo['誤分類回数']>0)]
        out.append(dict(条件=name(m),誤分類人数=len(z),被験者='、'.join(z['被験者']),誤分類方向='、'.join(f'{p.被験者} {p.正解}→{p.主な誤分類先}' for p in z.itertuples())))
    writecsv('27名学習1名評価_全条件の誤分類者.csv',pd.DataFrame(out))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    with (HERE/'検証記録.json').open('x',encoding='utf-8') as f:json.dump(dict(person_condition_rows=len(d),schemes=['weighted_all28'],
        all_counts_and_rates_match_saved_predictions=True,all_source_files_unchanged=True,
        interpretation='Empirical error frequency conditional on saved random splits, not model confidence or independent future risk'),f,ensure_ascii=False,indent=2)
    print('Verified',len(d),'person-condition rows. Workbook saved.')
    print(pd.DataFrame(out).to_string(index=False))

if __name__=='__main__':main()
