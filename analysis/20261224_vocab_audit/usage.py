from sources import *
def records():
    cases=[json.loads(r) for r in (H/'replay.jsonl').read_text().splitlines()]
    assert len(cases)==len({(c['pid'],c['q']) for c in cases})==204
    return cases
def detail(cases):
    rows=[];state=[]
    for c in cases:
        p,q=c['pid'],c['q']
        for key,db in [('v1',per),('rag',rag)]:
            a=c[key+'_trace'];v=c[key]
            ok=v==c['save_'+key] and (key=='v1' or c['terms']==c['expected_terms'])
            hist=key=='v1' and int(p[1:])<=28
            stage='採用あり' if v>0 else '抽出候補0' if not a else '個別値は正だが回答全体を0に抑制' if any(t['value']>0 for t in a) else '正の採用値なし'
            chk='当時の記録' if hist else '再現・得点一致' if ok else '再現・不一致（参考）'
            common=dict(参照先='専用' if key=='v1' else '直近',対象='32名' if int(p[1:])<=32 else '追加2名',ID=p,設問=q,確認=chk)
            state.append(dict(**common,保存値=c['save_'+key],照合値=v,候補数=len(a),回答区分=stage))
            for t in a:
                exact=t['kind']=='exact'
                dest=t['matched_term']
                assert dest in db
                if key=='v1': assert t['matched_id']==int(db[dest]['id'])
                general=t.get('general') or (t.get('general_min') is not None and t.get('general_min')<=2)
                sim=t.get('similarity',None)
                val=t['value']
                used=val>0 and v>0
                why='採用' if used else '回答全体の0化' if val>0 else '一般語除外' if general else '類似度不足' if sim is not None and sim<.5 else 'その他0'
                rows.append(dict(**common,候補=t['candidate'],辞書語=dest,照合='完全' if exact else '類似',類似度=round(sim,5) if sim is not None else '',語の値=round(val,5),最終扱い=why,回答難易度=v,辞書ID=db[dest]['id']))
    return rows,state
def group(rows):
    d=C.defaultdict(list)
    for r in rows:d[r['辞書語']].append(r)
    return d
def unique(a):
    return len({(r['ID'],r['設問']) for r in a})
def example(a):
    c=C.Counter(r['候補'] for r in a if r['照合']=='類似')
    return ' / '.join(f'{term} ({n})' for term,n in c.most_common(4))
def db_table(db,rows,cases):
    full=group(rows)
    body={(c['pid'],c['q']):norm(c['body']) for c in cases[:192]}
    res=[]
    for t,r in db.items():
        a=full[t]
        b=[e for e in a if e['対象']=='32名']
        pos=[e for e in b if e['最終扱い']=='採用']
        e=[x for x in pos if x['照合']=='完全']
        m=[x for x in pos if x['照合']=='類似']
        allpos=[e for e in a if e['最終扱い']=='採用']
        flag='1 完全一致あり' if e else '2 類似のみ' if m else '3 照合のみ' if b else '4 照合なし'
        base=dict(辞書語=t,区分=flag,採用回答数=unique(pos),採用人数=len(set(h['ID'] for h in pos)),完全採用回答数=unique(e),類似採用回答数=unique(m),照合回答数=unique(b),類似採用の元候補=example(m),難易度=int(r['level']),登録頻度=int(r['frequency'] or 0),全34名採用回答数=unique(allpos),全34名照合回答数=unique(a),辞書ID=r['id'])
        if db is per:
            base.update(回答文に表記あり=sum(bool(pat(t).search(txt)) for txt in body.values()),登録元PDF番号=labs(src[t]),直近にも同表記='有' if t in rag else '無')
        res.append(base)
    return sorted(res,key=lambda a:(a['区分'],-a['採用回答数'],-a['照合回答数'],int(a['辞書ID'])))
def papers(rows):
    out=[];long=[];diag=[]
    active={a['辞書語'].casefold() for a in rows if a['採用回答数']}
    direct={a['辞書語'].casefold() for a in rows if a['完全採用回答数']}
    concepts_in=read(H/'概念32_登録までの経路.csv')
    for d in docs:
        k=d['pdf_name'];n=k.split('.')[0]
        adopted=top[k]
        body=[r['確認対象'] for r in concepts_in if n in r['本文PDF番号'].split()]
        for pol in read(H/'設問別_日英用語.csv'):
            t=pol['日本語']
            if n not in pol['日本語PDF番号'].split() and norm(t) not in rank[k]: continue
            j=rank[k].get(norm(t))
            diag.append(dict(旧設問=pol['旧設問'],語=t,PDF=k,単独候補順位=j if j else '候補なし',そのPDFで採用='○' if j and j<=20 else '－',タイトル=d['title']))
        for t in sorted(adopted,key=rank[k].get):
            long.append(dict(PDF=k,順位=rank[k][t],登録語=pres[t],採用区分='完全あり' if t in direct else '類似のみ' if t in active else '不採用・照合なし',タイトル=d['title']))
        out.append(dict(PDF=k,言語=d['language'],登録語数=len(adopted),完全採用語数=len(direct&adopted),類似のみ語数=len((active-direct)&adopted),本文の概念表記数=len(body),本文の概念表記=' / '.join(body),タイトル=d['title'],登録語=' / '.join(pres[t] for t in sorted(adopted,key=rank[k].get))))
    save('PDF39_登録と採用',out);save('PDF別_上位20語',long);save('PDF別_設問の日本語候補順位',diag)
if __name__=='__main__':
    c=records()
    a,s=detail(c)
    save('照合先の明細',a);save('回答別照合',s)
    print(C.Counter((r['参照先'],r['確認']) for r in s))
    for name,db in [('専用',per),('直近',rag)]:
        d=db_table(db,[r for r in a if r['参照先']==name],c)
        print(name,C.Counter(r['区分'] for r in d))
        print('34',sum(r['全34名採用回答数']>0 for r in d))
        save(name+'_全語',d)
        save(name+'_採用語',[r for r in d if r['採用回答数']])
        if name=='専用':
            save('専用_不採用語',[r for r in d if not r['採用回答数']])
            papers(d)
    pairs=C.defaultdict(list)
    for z in a:
        if z['最終扱い']=='採用' and z['照合']=='類似':
            pairs[z['参照先'],z['候補'],z['辞書語']].append(z)
    out=[]
    for (which,word,term),events in pairs.items():
        extras=[r for r in events if r['対象']=='32名']
        out.append(dict(参照先=which,候補語=word,語彙DBの語=term,採用回答数=unique(extras),採用人数=len({z['ID'] for z in extras}),再現不一致回答数=unique([z for z in extras if '不一致' in z['確認']]),全34名採用回答数=unique(events),例=' / '.join(z['ID']+' '+z['設問'] for z in events[:4])))
    save('類似で採用された対応',sorted(out,key=lambda e:(e['参照先'],-e['採用回答数'])))

