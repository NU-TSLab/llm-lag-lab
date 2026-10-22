"""監査用の決定的スコアリング。V1は旧方式修正、V2は資料準拠の研究候補。"""
from pathlib import Path
import json,re,unicodedata,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
def normalize(text):
    return unicodedata.normalize('NFKC',text).replace('\u00ad','').casefold()
def candidates(text,nlp):
    doc=nlp(text);out=[]
    for candidate in [ent.text for ent in doc.ents]+[t.text for t in doc if t.pos_ in {'NOUN','PROPN'}]:
        term=re.sub(r'[^\wぁ-んァ-ン一-龥ー・]','',candidate).strip()
        if len(term)>=2 and term not in out:out.append(term)
    return out[:20]
def weighted(values):
    return round(float(np.average(values,weights=[(v+1)**.35 for v in values])),2) if values else 0.
class StableScorer:
    def __init__(self,nlp,encode):
        self.nlp=nlp;self.encode=encode
        self.terms=sorted(json.loads((HERE/'technical_terms_snapshot.json').read_text()),key=lambda x:x['id'])
        self.exact={t['term'].lower():t for t in self.terms}
        self.general={}
        for r in json.loads((HERE/'general_matches_snapshot.json').read_text()):
            self.general.setdefault(r['lemma'].lower(),[]).append(r)
        self.vectors=np.array([json.loads(t['embedding']) for t in self.terms],dtype=float)
        self.vectors/=np.linalg.norm(self.vectors,axis=1,keepdims=True)
        self.concepts=json.loads((HERE/'concepts.json').read_text())
    def v1(self,text):
        values=[];trace=[];exact_hits=0
        for term in candidates(text,self.nlp):
            exact=self.exact.get(term.lower())
            if exact:
                value=float(exact['freq_level'] if exact['freq_level'] is not None else exact['difficulty']);exact_hits+=1
                trace.append(dict(candidate=term,matched_term=exact['term'],matched_id=exact['id'],kind='exact',value=value));values.append(value);continue
            vec=np.array(self.encode(term));sim=self.vectors@(vec/np.linalg.norm(vec));i=int(np.argmax(sim));near=self.terms[i];similarity=float(sim[i])
            rows=self.general.get(near['term'].lower(),[])
            # 一般語とする根拠がいずれかのコーパスにあるなら保守的に一般語扱い。
            general_min=min((r['difficulty'] for r in rows),default=None)
            base=float(near['freq_level'] if near['freq_level'] is not None else near['difficulty'])
            value=0. if similarity<.5 or (general_min is not None and general_min<=2) else 1+(base-1)*similarity
            values.append(value);trace.append(dict(candidate=term,matched_term=near['term'],matched_id=near['id'],kind='semantic',similarity=similarity,general_levels=sorted(set(r['difficulty'] for r in rows)),general_min=general_min,value=value))
        score=0. if not values or (exact_hits==0 and sum(v>0 for v in values)<=1) else weighted(values)
        return score,trace
    def v2(self,text):
        """長い表記を優先し、重なり・同一概念を二重計上しない。意味の正誤は判定しない。"""
        text=normalize(text);found=[]
        for c in self.concepts:
            for alias in [c['term'],*c['aliases']]:
                alias=normalize(alias)
                # 英字略号が単語の途中に現れる場合は不採用。
                pat=re.escape(alias)
                if re.fullmatch('[a-z0-9 -]+',alias):pat=r'(?<![a-z0-9])'+pat+r'(?![a-z0-9])'
                for match in re.finditer(pat,text):found.append((match.start(),match.end(),c,alias))
        found.sort(key=lambda x:(-(x[1]-x[0]),x[0],x[2]['term']));chosen=[];occupied=[];seen=set()
        for start,end,c,alias in found:
            if any(start<e and end>s for s,e in occupied):continue
            occupied.append((start,end))
            if c['term'] in seen:continue
            seen.add(c['term']);chosen.append(dict(term=c['term'],alias=alias,start=start,end=end,level=c['level'],basis=c['basis']))
        chosen.sort(key=lambda x:x['start']);return weighted([x['level'] for x in chosen]),chosen
