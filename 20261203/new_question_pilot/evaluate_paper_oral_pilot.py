"""Apply the supplied paper-to-oral rule to this two-person pilot, with provisional ordinal oral scores."""
from pathlib import Path
from itertools import product
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'paper_oral_evaluation'
ASR=HERE/'asr_verified_private'
SOURCE=ROOT/'audio_inputs/新規/ Materials/paper_oral_relation.md'
sys.path.insert(0,str(ROOT/'diagnosis'))
from make_weekly_progress_figures import plt,pd,np,line,rect,INK,MUTED,TEAL,BLUE,TEAL_BG,WHITE,LIGHT,LINE,RED
from sklearn.metrics import cohen_kappa_score

BITS={
    'N01':'11111 00010 01111 10001 11110',
    'N02':'11111 10000 11111 10111 10011',
}
TOPICS=[('製造とコスト',((1,3),(2,),(19,))),('薄膜と光吸収',((5,),(4,6),(20,))),
        ('鉛の置き換え',((7,),(),(25,))),('発電の仕組み',((11,17),(10,12),(22,))),
        ('劣化と対策',((13,15),(14,),(21,23))),('構成と測定', ((),(16,18),(24,)))]
KEY='C A A D D B B C C A D D B B B C A A C C B D A D A'.split()
# ASR-based single judgment; no claim of a transcript verified by a human. Award 3 for
# two or more material-consistent links, not just two assertions. Do not reward errors,
# repetition, or correct facts unrelated to the requested theme. Source wording is not required.
ORAL={
'N01':[
 (2,'低温で作れることをコスト低下につなげた。溶液塗布・乾燥などの工程は示していない。','15〜27秒','低温工程と製造コスト','正答した問1の塗布・乾燥は口頭で確認できない'),
 (3,'シートへの塗布から薄膜化、壁・窓への設置を結び付けた。光吸収係数には触れない。','1〜32秒','シートへの塗布・薄膜・設置','問6の光吸収係数は筆記誤答・口頭でも省略'),
 (1,'鉛の環境影響を理由に挙げたが、代替材料の技術的な弱点は説明できなかった。','2〜37秒','鉛の環境影響','代替技術の弱点は説明なし'),
 (2,'光による電子の状態変化と移動を説明した。正孔と電極への選択的な取り出しは不明。','12〜28秒、31〜42秒','光・電子の状態変化と移動','読み上げのような29.6〜30.9秒は加点しない'),
 (3,'湿気と熱の両方を劣化に結び付け、防湿に外側から覆う方法を説明した。','8〜46秒','水分・熱・封止','熱劣化専用の対策は言及なし'),
 (2,'測定方向で値が変わり、効率や改良効果を比べにくいと説明した。イオン移動等の機構は不明。','19〜58秒','順逆の違い・正確な比較が難しい','機構の具体的説明なし'),
],
'N02':[
 (3,'少ない材料と、より低い処理温度をそれぞれ製造コストの低下につなげた。','7〜35秒','材料量・温度とコスト','シリコン工程の温度は資料と一致せず、数値は加点しない'),
 (3,'薄膜化→軽量化→荷重制約のある場所への設置を結び付けた。光吸収係数の言及なし。','1〜24秒','薄膜・軽量・設置制約','1/1000は本来厚みに関する資料の比較'),
 (1,'スズが代替候補であることは述べたが、鉛の毒性やスズが空気中で酸化する機構を正しく説明していない。','1〜47秒','代替候補としてスズ','問25は正答だが、口頭ではスズの弱点を水分との結合と説明'),
 (2,'光により電子が移り、残った穴に言及した。電極への取り出しは説明していない。','4〜25秒','光・電子・正孔','電子・正孔への言及だけで装置全体の説明とは扱わない'),
 (2,'加熱による出力低下と防湿のための封止を説明。湿気劣化を鉛そのものの水との結合とした部分は加点しない。','2〜52秒','高温による性能低下・封止','熱対策は説明せず、湿気劣化の材料を混同'),
 (2,'測定方向の差と性能を決めにくいことを説明。電荷に関する断片はあるが、方向依存の機構は特定できない。','8〜62秒','順逆の違い・測定値の扱い','認識が不明瞭な語を正答への加点に使わない'),
],}


def prediction(a,group):
    # Empty levels are skipped: O3 can reach 3 when L1+L3 pass; O6 failed L2 -> 1.
    for lev,nums in enumerate(group,1):
        if nums and not all(a[i] for i in nums):return lev-1
    return 3


def save(rows,name):
    pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def main():
    if OUT.exists():raise FileExistsError(OUT)
    doc=SOURCE.read_text(encoding='utf-8');assert all(k in doc for k in ['問1, 3','問4, 6','問10, 12','問21, 23','問16, 18','基礎の問題に誤答あり'])
    scores={p:{i+1:int(v) for i,v in enumerate(b.replace(' ',''))} for p,b in BITS.items()}
    assert [sum(v.values()) for v in scores.values()]==[16,18] and all(len(v)==25 for v in scores.values())
    covered=[v for _,g in TOPICS for v0 in g for v in v0];assert len(covered)==len(set(covered))==23 and set(range(1,26))-set(covered)=={8,9}
    for p in ORAL:
        for j in range(1,7):
            d=json.loads((ASR/f'{p}_q{j}.json').read_text());assert d['pilot_id']==p and d['question']==f'q{j}' and len(d['segments'])>0
    wv=pd.read_csv(HERE/'features/音声特徴_全14録音.csv').set_index(['pilot_id','question_id'])
    person=[];answers=[];mappings=[];paper=[]
    for n,(topic,g) in enumerate(TOPICS,1):
        for lv,ns in enumerate(g,1):
            mappings.extend(dict(item=i,oral=f'O{n}',theme=topic,stage=f'L{lv}') for i in ns)
    mappings+= [dict(item=i,oral='なし',theme='ABX₃・Xサイト',stage='対応外') for i in (8,9)]
    for info in sorted(mappings,key=lambda v:v['item']):
        i=info['item'];paper.append(dict(**info,expected_key=KEY[i-1],N01_correct=scores['N01'][i],N02_correct=scores['N02'][i]))
    for p,a in scores.items():
        ori=0;ref=0
        for k,(theme,g) in enumerate(TOPICS,1):
            nums=[i for group in g for i in group];grade,why,ts,mentioned,limit=ORAL[p][k-1]
            expected=prediction(a,g);ori+=grade;ref+=expected
            first='なし'
            for st,items in enumerate(g,1):
                bad=[f'問{i}' for i in items if not a[i]]
                if bad:
                    first='L'+str(st)+'の'+'/'.join(bad);break
            vox=wv.loc[(p,f'q{k}')]
            answers.append(dict(participant=p,oral=f'O{k}',theme=theme,paper_n=len(nums),paper_correct=sum(a[i] for i in nums),
                paper_items=' / '.join(f'{i}{"○" if a[i] else "×"}' for i in nums),first_gate=first,predicted_oral_level=expected,
                pilot_oral_level=grade,gap=grade-expected,provisionally_credited=mentioned,judgment=why,asr_support_times=ts,uncredited_or_limit=limit,
                run_mean_s=vox.run_mean,internal_activity_ratio=vox.ratio,average_pause_s=vox.pause_mean))
        person.append(dict(participant=p,paper_correct=sum(a.values()),paper_score_100=4*sum(a.values()),
            **{f'L{lv+1}_correct':sum(a[i] for _,g in TOPICS for i in g[lv]) for lv in range(3)},
            l1_total=8,l2_total=8,l3_total=7,unpaired_correct=a[8]+a[9],unpaired_total=2,
            oral_prediction=ref,oral_provisional=ori,oral_max=18))
    h=pd.DataFrame(answers);k=h.predicted_oral_level.to_numpy();z=h.pilot_oral_level.to_numpy();g=z-k
    tab=dict(n_people=2,n_question_person_pairs=12,exact=int((g==0).sum()),within_one=int((abs(g)<=1).sum()),
             actual_higher=int((g>0).sum()),actual_lower=int((g<0).sum()),mean_abs_gap=float(abs(g).mean()),
             linear_weighted_kappa=float(cohen_kappa_score(k,z,labels=[0,1,2,3],weights='linear')),
             quadratic_weighted_kappa=float(cohen_kappa_score(k,z,labels=[0,1,2,3],weights='quadratic')),
             nominal_score_not_reliability='Single provisional nonblinded reading of automatic transcripts; 12 pairs are not independent participants; thresholds for three understading classes not validated.')
    # Sensitivity only for the two distinctly borderline readings: A-O2 implicit application
    # mechanism, and B-O4 whether light/electron/hole links suffice without extraction.
    diff=[]
    for va,vb in product([2,3],[2,3]):
        zz=z.copy();zz[1]=va;zz[9]=vb
        diff.append(dict(N01_O2=va,N02_O4=vb,exact=int((zz==k).sum()),
                linear_kappa=cohen_kappa_score(k,zz,labels=[0,1,2,3],weights='linear')))
    OUT.mkdir();save(answers,'口頭6問_筆記の予測と暫定採点.csv');save(paper,'筆記25問_正誤と対応.csv');save(person,'被験者別_段階得点.csv');save(diff,'暫定採点の読み方_感度.csv')
    (OUT/'一致の記述集計.json').write_text(json.dumps(tab,ensure_ascii=False,indent=2))
    print(pd.DataFrame(person).to_string(index=False));print(json.dumps(tab,ensure_ascii=False,indent=2))
    figure(h)


def figure(h):
    f=plt.figure(figsize=(13.33,8.2),facecolor=WHITE)
    line(f,.048,.943,'新版の理解度評価｜予備検証・2名',12,TEAL,'bold')
    line(f,.048,.870,'筆記から予測した水準と、口頭で説明できた水準',23,INK,'bold')
    line(f,.048,.801,'正答＝筆記の対応問の正答数。口頭の予測と暫定採点は0〜3点。比較単位は同じ口頭設問。',11,MUTED)
    xs=[.048,.29,.398,.506,.614,.722,.830,.938]
    names=['口頭のテーマ','筆記正答','口頭予測','口頭採点','筆記正答','口頭予測','口頭採点']
    line(f,.452,.739,'被験者A（64点）',14,TEAL,'bold',ha='center');line(f,.776,.739,'被験者B（72点）',14,TEAL,'bold',ha='center')
    for j,label in enumerate(names):
        x,r=xs[j:j+2];rect(f,x+.002,.644,r-x-.004,.062,BLUE,BLUE,.007)
        line(f,(x+r)/2,.675,label,10.6,WHITE,'bold',ha='center')
    for i,(topic,g) in enumerate(TOPICS,1):
        v=h[h.oral.eq(f'O{i}')].set_index('participant');y=.599-(i-1)*.075
        vals=[(f'O{i}　{topic}',False,False)]
        for key in ['N01','N02']:
            row=v.loc[key];vals+= [(f'{row.paper_correct}/{row.paper_n}',False,False),
                (str(row.predicted_oral_level),False,False),(str(row.pilot_oral_level),True,row.gap!=0)]
        for j,(label,actual,moved) in enumerate(vals):
            x,r=xs[j:j+2];rect(f,x+.002,y-.028,r-x-.004,.056,TEAL_BG if actual else LIGHT,LINE,.006)
            color=RED if moved else INK
            line(f,(x+r)/2,y,label,11,color,'bold' if actual or j==0 else 'regular',ha='center')
    line(f,.048,.152,'赤字：筆記からの予測と不一致。O3・O4の予測は両名とも0だったが、口頭には正しい内容が一部あった。',10.3,TEAL,'bold')
    line(f,.048,.090,'口頭は自動文字起こしに基づく単独の暫定採点。2名の予備結果のみで、テストの妥当性は確定できない。',9.4,MUTED)
    for x in ['png','pdf']:f.savefig(OUT/f'図_筆記と口頭の対応.{x}',dpi=200,facecolor=WHITE)
    plt.close(f)


if __name__=='__main__':main()
