from pathlib import Path
import unicodedata as ud,json,csv,re,os,collections as C
os.umask(0o077)
H=Path(__file__).resolve().parent
R=H.parents[1]
V=R/'20261022/vocabulary_stability_repair'
P=R/'perovskite/work/all'
def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
    assert rows
    with (H/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for r in rows:
            w.writerow({k:"'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t')) else v for k,v in r.items()})
def norm(t):return re.sub(r'\s+',' ',ud.normalize('NFKC',t).replace('\xad','').casefold()).strip()
def pat(t):
    t=norm(t)
    if re.search('[a-z]',t):return re.compile(r'(?<![a-z0-9])'+re.escape(t)+r'(?![a-z0-9])')
    return re.compile(re.escape(t))
def hit(words,arr):
    regex=[pat(w) for w in words]
    return {k for k,t in arr.items() if any(q.search(t) for q in regex)}
def labs(ps):return ' '.join(str(z) for z in sorted(int(k.split('.')[0]) for k in ps))
def voc(db):return {r['term']:r for r in read(H/(db+'.csv'))}
per=voc('Perovskite_db')
rag=voc('ragdb')
pres={t.casefold():t for t in per}
assert len(per)==458 and len(rag)==67165
docs=read(P/'metadata.csv')
rank={k:{t:j for j,(t,n) in enumerate(rows,1)} for k,rows in json.loads((H/'paper_terms.json').read_text()).items()}
docids=[d['pdf_name'] for d in docs]
txt={k:[] for k in docids}
for cl in (P/'chunks.jsonl').read_text().splitlines():
    c=json.loads(cl)
    if not c.get('is_reference'):txt[c['pdf_name']].append(norm(c['content']))
txt={k:'\n'.join(t) for k,t in txt.items()}
assert set(txt)==set(rank) and len(txt)==39
top={k:{t for t,j in rr.items() if j<=20} for k,rr in rank.items()}
src={t:[k for k in top if t.casefold() in top[k]] for t in per}
assert all(int(per[t]['frequency'])==len(s) for t,s in src.items())
assert set(pres)==set.union(*top.values())
assert all(int(r['freq_level'])==int(per[r['term']]['level']) and int(r['frequency'])==int(per[r['term']]['frequency']) for r in read(P/'technical_terms_candidates.csv'))
concepts=json.loads((V/'concepts.json').read_text())
extra=[('q1','光吸収係数','absorption coefficient'),('q1','塗布','coating'),('q2','誘電率','dielectric constant|permittivity'),('q2','励起子','exciton|excitons'),('q2','励起子束縛エネルギー','exciton binding energy'),('q3','電子輸送層','electron transport layer|ETL'),('q3','正孔輸送層','hole transport layer|HTL'),('q3','電子','electron|electrons'),('q3','正孔','hole|holes'),('q4','親水性','hydrophilicity|hydrophilic'),('q4','水分','moisture'),('q4','水素結合','hydrogen bond|hydrogen bonding'),('q5','ヒステリシス','hysteresis'),('q5','掃引','scan|sweep'),('q6','スズ','tin|Sn'),('q6','鉛','lead|Pb'),('q6','酸化','oxidation')]
def audit_sources():
    rows=[]
    shown=C.defaultdict(list)
    for c in concepts:
        t=c['term'];tags=[t,*c['aliases']]
        n={norm(s) for s in tags}
        raw=hit(tags,txt)
        for k in raw:shown[k].append(t)
        candidate={k for k,r in rank.items() if n.intersection(r)}
        db=n.intersection(pres)
        why='① 正式名で登録' if t in per else '② 別名のみ登録' if db else '③ 候補にはあるが上位20外' if candidate else '④ 本文にあるが単独候補なし' if raw else '⑤ 指定表記を本文で未確認'
        rr=[rr[z] for rr in rank.values() for z in n if z in rr]
        rows.append(dict(確認対象=t,別名=' / '.join(tags[1:]),分類=why,本文PDF数=len(raw),単独候補PDF数=len(candidate),最高順位=min(rr,default=''),専用DB登録語=' / '.join(sorted(pres[x] for x in db)),直近DB登録語=' / '.join(a for a in tags if a in rag),本文PDF番号=labs(raw),候補PDF番号=labs(candidate)))
    save('概念32_登録までの経路',rows)
    print(C.Counter(r['分類'] for r in rows))
    rows=[]
    for q,t,en in extra:
        ja=hit([t],txt);eng=hit(en.split('|'),txt)
        rr=[r[norm(t)] for r in rank.values() if norm(t) in r]
        rows.append(dict(旧設問=q,日本語=t,英語の検索表記=en,日本語PDF数=len(ja),英語PDF数=len(eng),どちらかのPDF数=len(ja|eng),日本語候補PDF数=len(rr),日本語最高順位=min(rr,default=''),専用DB日本語='登録' if t in per else 'なし',専用DB英語=' / '.join(pres[norm(w)] for w in en.split('|') if norm(w) in pres),直近DB日本語='登録' if t in rag else 'なし',日本語PDF番号=labs(ja),英語PDF番号=labs(eng)))
    save('設問別_日英用語',rows)
    return shown
if __name__=='__main__':audit_sources()

