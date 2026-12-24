from pathlib import Path
import os,sys,csv,json,collections
os.umask(0o077)
H=Path(__file__).resolve().parent
D=H.parents[1]/'perovskite'
sys.path.insert(0,str(D/'scripts'))
import extract_terms as ex
base=D/'work/all'
chunks=[json.loads(s) for s in (base/'chunks.jsonl').read_text().splitlines()]
display={}
p={}
for lang,model in [('ja','ja_ginza'),('en','en_core_web_sm')]:
    nlp=ex.spacy.load(model,disable=['textcat'])
    sel=[c for c in chunks if not c.get('is_reference') and (c['language']=='en')==(lang=='en')]
    for i,(c,doc) in enumerate(zip(sel,nlp.pipe((z['content'] for z in sel),batch_size=16))):
        for term in ex.terms_from_doc(doc,lang):
            k=term.casefold()
            p.setdefault(c['pdf_name'],collections.Counter())[k]+=1
            display.setdefault(k,term)
        if i%500==0:print(lang,i,len(sel),flush=True)
t=collections.Counter(k for cnt in p.values() for k,n in cnt.most_common(20))
src={r['term'].casefold():int(r['frequency']) for r in csv.DictReader((base/'technical_terms_candidates.csv').open())}
print('compare',len(p),len(t),len(src),t==src,flush=True)
with (H/'paper_terms.json').open('x') as f:
    json.dump({pdf:cnt.most_common() for pdf,cnt in p.items()},f,ensure_ascii=False)

