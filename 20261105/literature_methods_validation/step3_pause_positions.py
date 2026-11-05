"""Automatic, unverified clause/pause proxies; no human semantic gold is invented."""
from common import *
import re,unicodedata,difflib,spacy,ginza,argparse
from sudachipy import dictionary
O=OUT/'step3';O.mkdir(exist_ok=True)
NAMES=['within_pause_rate_100chars','boundary_pause_rate_per_clause','post_within_pause_mora_rate_proxy']
def clean(t):return ''.join(c for c in unicodedata.normalize('NFKC',t) if c.isalnum() or c=="'")
def mask_for(db):
    c=a.WIN;t=max(np.percentile(db,10)+c['alpha']*(np.percentile(db,90)-np.percentile(db,10)),db.max()-c['cap_db'])+c['shift_db'];mask=db>t
    for s,e in a.m.spans(mask):
        if e-s<round(c['min_speech_seconds']/.01):mask[s:e]=False
    for s,e in a.m.spans(~mask):
        if s>0 and e<len(mask) and e-s<round(c['gap_seconds']/.01):mask[s:e]=True
    return mask
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');args=parser.parse_args()
    g,_,_,meta=initialize();nlp=spacy.load('ja_ginza');tok=dictionary.Dictionary().create()
    mp=pd.read_csv(a.r.OUT/'recording_map.csv').set_index(['participant_id','question_id'])
    rows=[];events=[]
    for k,(pid,q) in enumerate(zip(g['who'],g['q']),1):
        path=O/'private_alignment'/f'{pid}_{q}.json'
        if not path.exists():
            if args.partial:continue
            raise RuntimeError(f'Alignment is incomplete: {pid}/{q}')
        rec=json.loads(path.read_text());text=rec['original_transcript'];words=rec['words']
        target=clean(text);joined=''.join(clean(w['text']) for w in words)
        matcher=difflib.SequenceMatcher(a=joined,b=target,autojunk=False)
        mapping={aa+i:bb+i for aa,bb,n in matcher.get_matching_blocks() for i in range(n)}
        coverage=len(mapping)/max(1,len(target))
        doc=nlp(text);clauses=ginza.clauses(doc)
        boundaries=sorted(set(len(clean(text[:max(t.idx+len(t.text) for t in clause)])) for clause in clauses if clause))
        offset=0
        for w in words:
            unit=clean(w['text']);positions=[mapping[i] for i in range(offset,offset+len(unit)) if i in mapping]
            w['char_start']=min(positions) if positions else None;w['char_end']=max(positions)+1 if positions else None
            reading=''.join(t.reading_form() for t in tok.tokenize(w['text']))
            w['mora']=len(re.findall(r'[ァ-ヶー]',reading))-len(re.findall('[ァィゥェォャュョヮ]',reading))
            offset+=len(unit)
        validwords=[w for w in words if w['end']>w['start'] and w['char_start'] is not None]
        nonzero=len(validwords)/max(1,len(words))
        monotonic=all(words[i]['start']>=words[i-1]['start']-1e-8 and words[i]['end']>=words[i-1]['end']-1e-8 for i in range(1,len(words)))
        bounded=all(0<=w['start']<=w['end']<=rec['duration']+.1 for w in words)
        ri=int(mp.loc[(pid,q),'answer']);mask=mask_for(g['db'][ri]);runs=a.m.spans(mask);first,last=runs[0][0],runs[-1][1]
        pauses=[(s*.01,e*.01) for s,e in a.m.spans(~mask) if s>first and e<last]
        local=[]
        for s,e in pauses:
            left=[w for w in validwords if w['end']<=s+.12]
            right=[w for w in validwords if w['start']>=e-.12]
            label='unresolved';lw=max(left,key=lambda w:w['end']) if left else None;rw=min(right,key=lambda w:w['start']) if right else None
            if lw and rw and 0<=s-lw['end']+.12<=.62 and 0<=rw['start']-e+.12<=.62 and lw['char_end']<=rw['char_start']:
                label='boundary_candidate' if any(lw['char_end']<=b<=rw['char_start'] for b in boundaries) else 'within_candidate'
            post=np.nan
            if label=='within_candidate' and e-s>=.5:
                finish=min(last*.01,e+2);active=mask[int(np.ceil(e/.01)):int(np.floor(finish/.01))].sum()*.01
                count=sum(w['mora']*max(0,min(w['end'],finish)-max(w['start'],e))/(w['end']-w['start']) for w in validwords)
                if active>=.3:post=count/active
            ev=dict(participant_id=pid,question_id=q,start=s,end=e,duration=e-s,position=label,post2s_mora_rate_proxy=post)
            local.append(ev);events.append(ev)
        resolved=sum(z['position']!='unresolved' for z in local);pause_coverage=resolved/max(1,len(local))
        valid=rec['status']=='ok' and monotonic and bounded and coverage>=.95 and nonzero>=.8 and (not local or pause_coverage>=.5)
        intra=[z for z in local if z['position']=='within_candidate'];boundary=[z for z in local if z['position']=='boundary_candidate']
        post=[z['post2s_mora_rate_proxy'] for z in intra if np.isfinite(z['post2s_mora_rate_proxy'])]
        row=dict(participant_id=pid,question_id=q,cohort=meta.loc[pid,'cohort'],alignment_ok=rec['status']=='ok',
            text_match_coverage=coverage,positive_word_duration_ratio=nonzero,timestamps_monotonic=monotonic,timestamps_in_bounds=bounded,internal_pauses=len(local),classified_pauses=resolved,
            pause_classification_coverage=pause_coverage,automatic_qc_pass=valid,clause_candidates=len(clauses),
            within_pause_rate_100chars=100*len(intra)/max(1,len(target)) if valid else np.nan,
            boundary_pause_rate_per_clause=len(boundary)/max(1,len(clauses)) if valid else np.nan,
            post_within_pause_mora_rate_proxy=float(np.median(post)) if valid and post else np.nan)
        rows.append(row)
        if k%20==0:log(f'clause/pause candidates {k}/168')
    save(rows,O/('position_pilot_features.csv' if args.partial else 'answer_position_features.csv'));save(events,O/('position_pilot_events.csv' if args.partial else 'pause_position_events.csv'))
    dump(dict(features=NAMES,clause_detector='GiNZA ginza.clauses, normalized character end positions',
        pause_detector=a.WIN,word_pause_tolerance_seconds=.12,maximum_neighbor_distance_seconds=.5,
        automatic_qc='monotonic/in bounds; text coverage>=.95; positive word duration fraction>=.8; >=.5 pauses mapped unless none',
        post_window_seconds=2,long_pause_seconds=.5,post_rate='dictionary mora count apportioned by aligned word-time overlap / VAD activity within 2s; proxy, not manual phonetic rate',
        missing='failed QC -> all 3 NaN; no within long-pause window -> rate NaN; no pause -> counts zero',
        limitations=['alignment not manually validated','transcripts may omit fillers','written syntax model on spontaneous speech','energy activity includes potential breath/noise','same VAD-derived crop and pauses; not independent measurement gold']),O/('position_pilot_protocol.json' if args.partial else 'position_protocol.json'))
    log('POSITION FEATURES DONE');print(pd.DataFrame(rows).groupby('cohort').agg(n=('participant_id','size'),qc_pass=('automatic_qc_pass','sum')).to_string())
if __name__=='__main__':main()
