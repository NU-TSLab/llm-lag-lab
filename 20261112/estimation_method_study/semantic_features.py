"""Frozen September references, local E5 similarities; no answer grade/rationale is input."""
from research import *
import ast, re, socket
from sentence_transformers import SentenceTransformer


def main():
    source = ROOT / '20260915/run_steps1_to3.py'
    tree = ast.parse(source.read_text())
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ['REF','QUESTION','CONCEPT','MIS']:
                constants[name] = ast.literal_eval(node.value)
            elif name == 'NOANSWER':
                constants[name] = ast.literal_eval(node.value.args[0])
    assert set(constants)=={'REF','QUESTION','CONCEPT','MIS','NOANSWER'}
    d = FollowData()
    texts = d.frame.transcript_original.fillna('').astype(str).tolist()
    directory = Path('/home/ts-lab/.cache/huggingface/hub/models--intfloat--multilingual-e5-base/snapshots/835193815a3936a24a0ee7dc9e3d48c1fbb19c55')
    sources = [source, ROOT / '20260914/synthetic_counterfactual_stage1/question_spec_q1_q6.md']
    sources += [p.resolve() for p in directory.iterdir() if p.is_file()]
    csv_new('semantic/readonly_sources.csv', [dict(path=str(p),sha256=sha(p)) for p in sources])
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    def blocked(*a,**k):raise RuntimeError('Network disabled during semantic feature extraction')
    socket.socket.connect=blocked
    import torch
    torch.set_num_threads(2)
    model=SentenceTransformer(str(directory),local_files_only=True,device='cpu')
    lengths=[len(model.tokenizer.encode('query: '+t, truncation=False)) for t in texts]
    inputs=['query: '+t for t in texts]
    inputs+=['passage: '+constants['REF'][i] for i in range(1,7)]
    inputs+=['passage: '+constants['QUESTION'][i] for i in range(1,7)]
    started=time.monotonic()
    embeddings=model.encode(inputs,batch_size=8,normalize_embeddings=True,show_progress_bar=False)
    rows=[]
    for i,text in enumerate(texts):
        q=int(d.q[i])+1
        hits=[bool(re.search(p,text,re.I)) for p in constants['CONCEPT'][q]]
        misconceptions=[bool(re.search(p,text,re.I)) for p in constants['MIS'][q]]
        rows.append(dict(participant_id=d.ids[d.who[i]],question_id=f'q{q}',
            reference_similarity=float(embeddings[i]@embeddings[168+q-1]),
            question_similarity=float(embeddings[i]@embeddings[174+q-1]),
            concept_coverage=float(np.mean(hits)),concept_count=sum(hits),misconception_count=sum(misconceptions),
            no_answer=int(bool(re.search(constants['NOANSWER'],text))),
            log_characters=float(np.log1p(len(re.sub(r'\s','',text)))),
            tokenizer_length=lengths[i],truncated=bool(lengths[i]>model.max_seq_length)))
    csv_new('semantic/answer_features.csv',rows)
    with new_path('semantic/embeddings.npz').open('xb') as f:
        np.savez_compressed(f,answers=embeddings[:168],references=embeddings[168:174],questions=embeddings[174:])
    json_new('semantic/protocol.json',dict(model='intfloat/multilingual-e5-base',revision=directory.name,
        sources_unchanged=all(sha(p)==r.sha256 for p,r in zip(sources,pd.read_csv(OUT/'semantic/readonly_sources.csv').itertuples())),
        n_answers=168,existing_reference_and_patterns_date='20260915',
        inferred_from_response_grades=False,uses_actual_transcript_only=True,
        max_seq_length=model.max_seq_length,truncated_answers=sum(r['truncated'] for r in rows),
        seconds=time.monotonic()-started,no_external_inference=True,
        caution='Similarity/regex coverage are not correctness scores. Patterns were developed previously on old20; not independent or expert-validated.'))
    print('Semantic features completed',len(rows),'truncated',sum(r['truncated'] for r in rows),flush=True)


if __name__=='__main__':main()
