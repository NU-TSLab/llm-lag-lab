"""Old 28 train / revised pilot 2 predict, with no new labels or question correction."""
import argparse
import functools
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
from evaluate_audio_transfer import HERE, ROOT, CORE, LABELS, SCORES, Data, aggregate, classify, np, pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

VOCAB = ROOT / '20261022/vocabulary_stability_repair'
sys.path[:0] = [str(ROOT), str(VOCAB)]
TEXT = ['sentence_score', 'vocabulary_score']


def text_features(out, rows):
    import spacy
    import torch
    from audit_db import connect, rows as query
    from embedding_utils import PlamoEmbedder
    from scorer import StableScorer

    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261022)
    spec = importlib.util.spec_from_file_location('legacy_transfer', ROOT/'20260803/理解度推定.py')
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    history = pd.read_csv(VOCAB/'recomputed_text_features_168.csv')
    authenticated = HERE/'asr_verified_private'
    conn = connect()
    try:
        assert query(conn, 'SHOW transaction_read_only')[0]['transaction_read_only'] == 'on'
        columns = {v['column_name'] for v in query(conn, "SELECT column_name FROM information_schema.columns WHERE table_schema='public' AND table_name='sentence_difficulty'")}
        assert {'participant_id', 'source', 'vector'}.issubset(columns)
        sources = query(conn, 'SELECT source, count(*) AS n, count(participant_id) AS with_participant FROM sentence_difficulty WHERE vector IS NOT NULL GROUP BY source ORDER BY source')
        assert sum(v['n'] for v in sources) > 0
        assert all(v['with_participant'] == 0 for v in sources), 'Expected independently authored sentence reference; refuse subject-derived reference'
        nlp = spacy.load('ja_ginza')
        emb = PlamoEmbedder()
        emb.model.eval()
        emb.encode = functools.lru_cache(maxsize=800)(emb.encode)
        legacy_repo = legacy.PerovskiteRepository.__new__(legacy.PerovskiteRepository)
        legacy_repo.connection = conn
        legacy_repo.embedder = emb
        vocab = StableScorer(nlp, emb.encode)
        print('Local read-only reference, GiNZA and cached PLaMo ready', flush=True)
        checks = []
        for i in [0, 7, 14, 120, 130, 147]:
            h = history.iloc[i]
            s = legacy_repo.sentence_score(h.transcription, h.participant_id)
            v, _ = vocab.v1(h.transcription)
            checks.append(dict(history_row=i, sentence_saved=h.sentence_score, sentence_now=s, vocabulary_saved=h.vocabulary_v1, vocabulary_now=v))
            print('Reproduction check', i, round(float(s-h.sentence_score), 7), round(float(v-h.vocabulary_v1), 7), flush=True)
        pd.DataFrame(checks).to_csv(out/'テキスト特徴_再現確認.csv', index=False, encoding='utf-8-sig')
        text = []
        for r in rows.itertuples():
            entry = json.loads((authenticated/f'{r.pilot_id}_{r.question_id}.json').read_text())
            assert (entry['pilot_id'], entry['question']) == (r.pilot_id, r.question_id)
            content = ''.join(seg['text'] for seg in entry['segments']).strip()
            assert content
            s = legacy_repo.sentence_score(content, r.pilot_id)
            v, _ = vocab.v1(content)
            text.append(dict(pilot_id=r.pilot_id, question_id=r.question_id, sentence_score=s, vocabulary_score=v))
            print('New answer features', r.pilot_id, r.question_id, flush=True)
        t = pd.DataFrame(text)
        (out/'テキスト参照検証.json').write_text(json.dumps(dict(reference_sources=sources, check_count=len(checks),
            max_sentence_diff=max(abs(v['sentence_saved']-v['sentence_now']) for v in checks),
            max_vocabulary_diff=max(abs(v['vocabulary_saved']-v['vocabulary_now']) for v in checks)), ensure_ascii=False, indent=2))
        return t
    finally:
        conn.close()


def main(out):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(mode=0o700)
    d = Data()
    t_all = pd.read_csv(HERE/'features/音声特徴_全14録音.csv')
    norm = t_all.loc[t_all.question_id.eq('normal')].set_index('pilot_id')
    test = t_all.loc[~t_all.question_id.eq('normal')].sort_values(['pilot_id', 'question_id']).reset_index(drop=True)
    assert len(d.ids) == 28 and set(d.ids).isdisjoint(SCORES) and len(test) == 12
    t = text_features(out, test)
    t.to_csv(out/'12回答_テキスト特徴.csv', index=False, encoding='utf-8-sig')
    assert t[['pilot_id', 'question_id']].equals(test[['pilot_id', 'question_id']])
    ix = np.arange(len(d.x))
    y = d.coarse[d.who]
    floor = np.maximum(0.1*np.median(abs(d.reference[ix]), axis=0), .001)
    baseline = norm.loc[test.pilot_id, CORE].to_numpy()
    old_a = (d.raw - d.reference) / (abs(d.reference) + floor)
    new_a = (test[CORE].to_numpy() - baseline) / (abs(baseline) + floor)
    new_t = t[TEXT].to_numpy()
    old_t = d.g['text']
    classes, answers = [], []
    modes = {
        'テキストのみ': (old_t, new_t),
        '音声のみ': (old_a[:, 1:], new_a[:, 1:]),
        '統合型': (np.c_[old_t, old_a[:, 1:]], np.c_[new_t, new_a[:, 1:]]),
        '感度分析_音声のみ従来3特徴': (old_a, new_a),
        '感度分析_統合型従来3特徴': (np.c_[old_t, old_a], np.c_[new_t, new_a]),
    }
    prev = pd.read_csv(HERE/'results/新規2名の予測.csv').query('training == "旧28名"').set_index(['pilot_id', 'method'])
    for method, (historical, current) in modes.items():
        assert np.isfinite(historical).all() and np.isfinite(current).all()
        p = make_pipeline(SimpleImputer(strategy='median'), RobustScaler()).fit(historical)
        pred = classify(p.transform(historical), ix, y, p.transform(current))
        for pid, places in test.groupby('pilot_id', sort=False).indices.items():
            q, weights = aggregate(pred[places])
            if method in ['音声のみ', '感度分析_音声のみ従来3特徴']:
                reference = '主要_連続時間と発話割合_基準補正' if method == '音声のみ' else '感度_従来3特徴_基準補正'
                assert np.allclose([q['p_low'], q['p_middle'], q['p_high']], prev.loc[(pid,reference),['p_low','p_middle','p_high']].to_numpy(float), atol=1e-10, rtol=0)
            classes.append(dict(pilot_id=pid, method=method, training_n=28, new_written_score=SCORES[pid], **q))
            for j, pr, w in zip(places, pred[places], weights):
                answers.append(dict(pilot_id=pid, question_id=test.iloc[j].question_id, method=method,
                    prediction=LABELS[int(pr.argmax())], p_low=pr[0], p_middle=pr[1], p_high=pr[2], weight=w))
    for name, rows in [('被験者単位_三方式の予測.csv', classes), ('回答単位_予測と集約重み.csv', answers)]:
        pd.DataFrame(rows).to_csv(out/name, index=False, encoding='utf-8-sig')
    print(pd.DataFrame(classes)[['pilot_id','method','prediction','p_low','p_middle','p_high']].to_string(index=False), flush=True)


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--out', type=Path, default=HERE/'three_input_transfer')
    main(arg.parse_args().out)
