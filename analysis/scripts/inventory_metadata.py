"""Inventory recording, label, annotation, and split metadata without exposing source IDs."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re

import openpyxl
import pandas as pd

from inventory_audio import ROOT, DEFAULT_OUT, PRIV_MAN, PILOT_MAN, audio_paths, role, write

XLSX='テスト採点.xlsx'
SCORES=['score.csv','20261019/comprehension_models/input_audio/score.csv']
MANIFESTS=[PRIV_MAN,PILOT_MAN,'20261019/comprehension_models/input_audio/inputs.csv',
 '20261019/comprehension_models/artifacts/existing_data_manifest.csv','20261022/audio_inference_8/input_manifest.csv',
 '20261028/extended_vad_search/recording_map.csv','20261028/extended_vad_search/source_hashes_private.csv',
 '20261019/comprehension_models/transcriptions/session1/transcriptions.csv','20261022/text_audio_comparison/input_features_48.csv',
 '20261109/two_hour_research_audit/score_regression/official_scores.csv','20261112/item_difficulty_weighting/再採点_全28名.csv',
 '20261203/new_question_pilot/paper_oral_evaluation/筆記25問_正誤と対応.csv',
 '20261203/new_question_pilot/paper_oral_evaluation/被験者別_段階得点.csv',
 '20261203/new_question_pilot/paper_oral_evaluation/口頭6問_筆記の予測と暫定採点.csv',
 '20261023/oral_answer_content_audit/content_ratings_168.csv','20261023/oral_answer_paper_proxy/provisional_answer_labels.csv',
 '20261109/answer_label_independent_trial/outputs/run_ucqyxsb4/新規_回答内容ラベル168.csv',
 '20261013/answer_content_grading/answer_ratings_24.csv','20261013/knowledge_audio_analysis/features_28.csv',
 '20261013/continuous_speech_verification/audit_clip_index.csv','20261107/vad_listening_audit/private/selection_key.csv',
 '20261107/vad_listening_audit/reviewer/確認票.csv','20261107/vad_listening_audit/annotation_results/20261107_231744/review_status.csv',
 '20261124/persistent_error_cases/コピー照合一覧.csv','diagnosis/tables/audio_inventory.csv',
 '20260831/ascoe_stage12/output/ascoe_stage12_selection_quality.csv',
 '20261203/new_question_pilot/features/音声特徴_全14録音.csv','20261203/new_question_pilot/features/活動区間の時刻.csv',
 'diagnosis/tables/fold_split_audit.csv','20261123/audio_subset_holdout/splits.csv','20261112/repeated_holdout22_6/splits.csv',
 '20261112/repeated_holdout22_6/people.csv','20261112/item_difficulty_weighting/正誤行列_匿名.csv']
JSON_SOURCES={
 '20261107/vad_listening_audit/reviewer/items.json':'未記入の聴取票',
 '20261107/vad_listening_audit/聴取確認_回答.json':'聴取回答の初版。別採点者を意味しない',
 '20261107/vad_listening_audit/聴取確認_回答 (1).json':'聴取回答の修正版。理解度のラベルではない',
 '20261107/vad_listening_audit/protocol.json':'抽出条件',
 '20261028/extended_vad_search/protocol.json':'音声抽出・評価条件',
 '20261022/onset_fluency_validation/extraction_metadata.json':'抽出条件',
 '20261203/new_question_pilot/features/抽出の確認.json':'新版の抽出条件',
 '20261203/new_question_pilot/results/検証.json':'新版の比較条件',
 '20261203/new_question_pilot/paper_oral_evaluation/一致の記述集計.json':'新版の暫定採点の記録',
 '20261013/continuous_speech_verification/provenance.json':'切片作成元・実行条件',
 '20261013/answer_content_grading/provenance.json':'暫定採点の来歴',
 '20260831/ascoe_stage12/output/ascoe_stage12_summary.json':'外部コーパスの選定記録',
 '20261112/repeated_holdout22_6/protocol.json':'反復分割の設定',
 '20261123/audio_subset_holdout/protocol.json':'分割と条件の説明',
 'diagnosis/full_content_onset_archive_control/asr_protocol.json':'既存120件・再抽出48件のASRの来歴',
 '20261013/correction_log.json':'別実験の文字起こし修正履歴'}
JSON_SERIES={
 '20261022/onset_fluency_validation/private/R*.json':'従来の録音別抽出結果',
 '20261203/new_question_pilot/asr_verified_private/N*_q*.json':'新版の時刻付きASR（参照版）',
 '20261203/new_question_pilot/asr_private/N*_q*.json':'新版の時刻付きASR（別実行版）',
 '20261203/new_question_pilot/features/private/recording_*.json':'新版録音別抽出結果',
 'diagnosis/full_content_onset_archive_control/word_timestamps/P*_q*.json':'従来28名の単語時刻付き派生ASR',
 '20261013/transcripts_review/*.json':'知識条件別実験の照合用文字起こし',
 '20260803/article/*文字起こし.json':'別用途のASR'}

MEANINGS={
 'participant_id':'被験者ID（資料により原識別子／匿名ID）','pilot_id':'新版被験者の匿名ID','speaker_id':'外部コーパスの話者ID','participant':'被験者ID',
 '被験者':'採点表に記載された被験者ID','参加者ID':'参加者の元ID','テスト点数':'筆記試験の合計点','クラスタ':'筆記点に対応する低・中・高ラベル',
 'session_id':'プロトコル／フォルダ上のセッション識別子。実録音日時ではない','question_id':'設問ID（版内のみ）、normal等は基準録音',
 'question':'設問ID','topic':'設問のテーマ','oral':'口頭試問のテーマID','condition':'知識条件・処理条件等（資料による）','cohort':'収集群・実験群',
 'answer_audio':'回答音声パス','normal_audio':'通常会話等の基準音声パス','sentence_score':'文章難易度特徴の保存値',
 'vocabulary_score':'専門語彙難易度特徴の保存値','answer':'収録索引表の回答音声番号（recording に結合）',
 'baseline':'収録索引表の基準音声番号（recording に結合）','recording':'録音索引／内部ID','path':'元ファイルへのパス',
 'filename':'ファイル名','file':'ファイル名またはパス','kind':'回答／基準などの録音種別','source_path':'切片の元音声パス',
 'clip_file':'切片のファイル名またはパス','sha256':'ファイル内容のSHA-256（参照確認用）','transcript_sha256':'文字起こしのハッシュ',
 'transcript':'文字起こし、またはその格納先（表による）','transcript_original':'元文字起こし本文','text':'文字起こしテキスト',
 'response_id':'外部コーパスの回答ID','question_type':'外部コーパスのタスク種別','audio_file':'音声ファイル','text_file':'文字起こしファイル',
 'official_score':'従来の正式な筆記点','score':'得点（資料の採点定義に従う）','元点数':'従来の均一配点による得点',
 '再採点点数':'設問別重みを適用した派生得点','正答数':'筆記採点上の正答個数','answer_label':'暫定の回答内容ラベル（被験者ラベルと区別）',
 'answer_score':'口頭回答の暫定得点','content_score':'口頭回答内容の暫定点','alt_score':'別方式による口頭暫定点',
 'judge':'採点主体／採点手順の記録（独立した人間採点とは限らない）','grading_source':'暫定採点の出所',
 'grading_reason':'採点の理由','reason':'理由・選定理由等','review_required':'要確認かどうか','review':'要確認かどうか',
 'pilot_oral_level':'新版口頭の暫定0〜3点','predicted_oral_level':'筆記正誤の規則から予測した口頭0〜3点',
 'paper_score_100':'新版筆記の100点換算値','paper_correct':'筆記の正答数','paper_n':'テーマ対応筆記問数',
 'gap':'暫定口頭点と筆記からの予測点との差','uncertain':'聴取で判断に迷う印','notes':'任意の補足・注記',
 'events':'付けた音響イベントの配列','speech_intervals_clip_seconds':'切片内の発話区間（秒）',
 'type':'イベント等の種別','label':'分類ラベル／イベント区分（資料による）','audit_id':'聴取切片の匿名ID',
 'train_ids':'学習側の匿名被験者ID列','test_ids':'評価側の匿名被験者ID列','train_people':'学習側の被験者インデックス列',
 'test_people':'評価側の被験者インデックス列','person_index':'反復分割内の被験者対応表の整数ID',
 'scope':'分割方式','fold':'分割番号','trial':'試行番号','shared_speakers':'学習と評価に共通する話者数',
 'shared_recording_ids':'学習と評価に共通する録音ID数','shared_question_ids':'同じ版の共通設問ID数',
 'shared_person_session_proxies':'話者・便宜的セッションキーの重複数。実日時ではない',
 'bit_depth':'PCMのビット深度','original_subtype':'元音声サブタイプ','original_format':'元音声形式',
 'source_id':'マッピング前の原識別子','bytes':'ファイル容量（バイト）','token':'語の単位','word':'ASR認識語',
 'probability':'ASR側の単語確率（被験者の確信度ではない）','confidence':'推定確信度（元資料の定義に従う）',
 'transcript_file':'文字起こし本文の保存先','segment_json':'文字起こしの区間別JSONパス','text_edited_after_asr':'ASRから編集されたかの印',
 'transcription':'文字起こし本文','term_candidates':'抽出された専門語彙候補','元クラスタ':'元の均一配点ラベル','新クラスタ':'再採点後ラベル','ラベル変更':'元ラベルからの変化有無',
 'item':'筆記設問番号','theme':'口頭と対応づけた出題テーマ','stage':'設計上の認知段階','expected_key':'資料から定めた想定正答の選択肢',
 'unpaired_correct':'口頭と対応しない筆記設問での正答数','oral_prediction':'6テーマ分の筆記ベースの口頭予測点合計','oral_provisional':'6テーマ分の暫定口頭点合計',
 'paper_items':'対応筆記設問と正誤','first_gate':'段階ルールで最初に誤答が見つかった段階','provisionally_credited':'口頭暫定採点で認めた説明要素',
 'judgment':'暫定採点の根拠','uncredited_or_limit':'採点に含めなかった部分や制限','asr_support_times':'暫定採点の根拠になったASR区間',
 'direct_correct':'直接対応した筆記設問の正答数','direct_n':'直接対応した筆記設問の数','related_correct':'関連する筆記設問の正答数','related_n':'関連する筆記設問の数',
 'direct_items':'直接対応した筆記設問番号','related_items':'関連する筆記設問番号','primary_eligible':'直接対応ありとして主比較に含められるか',
 'recording_id':'録音索引','correct_content':'正答と判断した内容','missing_or_wrong':'欠落した内容・誤り','layer':'切片抽出上の比較区分',
 'analysis_span':'最初から最後の活動まで等の分析区間長','asr_context':'区間前後のASRテキスト','stratum':'切片抽出時の層','disagreement':'検出方式間の食い違い',
 'selection':'切片抽出の方式または選定理由','sample_cells':'層内から抽出した区間数','derived_audio_saved':'派生音声ファイルの保存有無',
 'dc_offset':'波形の平均成分','transcript_encoding':'文字起こしファイルの文字コード','transcript_characters':'文字起こしの文字数',
 'span':'最初から最後までの活動範囲','active_raw':'結合前の活動量','stereo_correlation':'左右チャネルの波形相関','run':'連続活動区間の番号',
 'truth':'評価で用いた正解クラス','blindness':'聴取・採点時に伏せた情報','before':'文字起こし修正前','after':'文字起こし修正後',
}


def meaning(name):
    k=name.split('.')[-1]; kl=k.lower()
    if k in MEANINGS:return MEANINGS[k],'名称・資料'
    if re.fullmatch(r'(Q|item)\d+',k) or re.fullmatch(r'問\d+_正誤',k): return '該当する筆記設問の正誤','名称・資料'
    if re.fullmatch(r'問\d+_獲得点',k):return '該当筆記設問の再採点における獲得点','名称・資料'
    if re.fullmatch(r'R\d+',k):return '匿名録音IDをキーに格納した参照値（実値は別ファイル）','名称・資料'
    if '/' in k:return 'ファイルパスをキーに格納した処理時の参照値','列名から推定'
    if re.fullmatch(r'N0[12]_correct',k):return '新版被験者ごとの設問正誤（1＝正答）','名称・資料'
    if re.fullmatch(r'L[123]_correct',k):return '基礎・理解・応用の段階別正答数','名称・資料'
    if k=='列28_無見出し':return '見出しなし。4×正答数に等しいか別途照合','値の照合'
    if k in ('start','end','duration') or re.search(r'(_s$|_seconds|_ms$|duration\b)',kl):return '名称で示される時間／区間（指定があれば秒・ミリ秒）','列名から推定'
    if 'sha256' in kl or kl.endswith('_hash'):return '対応する対象のハッシュ値','列名から推定'
    if any(s in kl for s in ['sample_rate','channels','subtype','format','frame','rms','peak','clip','pause','mora','vad','silence','speech','energy','f0','hz','db','flux','centroid','bandwidth','flatness','zcr','oov','onset','rms']):return '名称で示される音響・発話・ファイル品質または抽出設定の値','列名から推定'
    if any(s in kl for s in ['reason','note','warning','qc','review','status','flag','error','evidence','basis']):return '関連処理の状態・品質・注記・理由の欄','列名から推定'
    if any(s in kl for s in ['count','rate','ratio','total','mean','median','std','iqr','sd','percent','n_','_num','_low','_mid','_high','_new','_max','_min','p10','p90']):return '名称で示される件数・割合・集約値（元表に従う）','列名から推定'
    if any(s in kl for s in ['method','setting','model','threshold','source','policy','protocol','preprocessing','pooling','sampling','scope','seed','version','split','path','label','level','score','grading','condition','language','answer','selected','topic','decision','train','test','position']):return '名称で示される出所・処理条件・ラベル・得点など','列名から推定'
    return f'「{k}」の名称で記録された項目。厳密な定義・単位は元資料で要確認','未確認'


def read_csv(path):
    for enc in ('utf-8-sig','cp932'):
        try:return pd.read_csv(path,encoding=enc,keep_default_na=False),enc
        except UnicodeDecodeError:pass
    raise UnicodeError(str(path))


def missing(v):
    if v is None or v is pd.NA: return True
    if isinstance(v, (list,dict)):return not bool(v)
    if isinstance(v,str):return not v.strip() or v.strip().lower() in {'nan','null','none'}
    return bool(pd.isna(v))


def schema(src, section, records, kind, desc, rows, sources, cols=None):
    keys=list(dict.fromkeys(k for row in records for k in row)) if cols is None else list(cols)
    total=len(records)
    sources.append(dict(source=src,section=section,format=kind,n=total,n_columns=len(keys),description=desc))
    for k in keys:
        vals=[r.get(k) for r in records]; absent=sum(missing(v) for v in vals); note,status=meaning(k)
        rows.append(dict(source=src,section=section,format=kind,column=k,n_records=total,n_missing=absent,
                         missing_percent=round(100*absent/total,4) if total else None,meaning=note,certainty=status))


def survey_json(src, data, desc, rows, sources):
    block=data if isinstance(data,list) else [data]
    if not block or not all(isinstance(z,dict) for z in block):return
    def rec(sec, seq, depth):
        schema(src,sec,seq,'JSON',desc,rows,sources)
        if depth>=5:return
        for k in dict.fromkeys(k for r in seq for k in r):
            v=[r.get(k) for r in seq]; objs=[p for r in v if isinstance(r,list) for p in r if isinstance(p,dict)]
            mapped=[z for z in v if isinstance(z,dict)]
            if len(mapped)>0:rec(f'{sec}.{k}',mapped,depth+1)
            if objs:rec(f'{sec}.{k}[]',objs,depth+1)
    rec('root',block,0)


def check_disjoint(frame,key,group_train,group_test,universe=None):
    # Existing artifact ID layouts are semicolon-delimited or Python-style bracketed strings.
    def items(s):
        m=re.findall(r'P\d{3}',str(s)); return set(m) if m else set(re.findall(r'\d+',str(s)))
    results=[]
    for sc,g in frame.groupby(key) if key in frame.columns else [('20,000分割',frame)]:
        pairs=[(items(tr),items(te)) for tr,te in g[[group_train,group_test]].itertuples(index=False,name=None)]
        results.append(dict(scope=sc,n_splits=len(pairs),train_sizes=';'.join(map(str,sorted({len(a) for a,b in pairs}))),
            test_sizes=';'.join(map(str,sorted({len(b) for a,b in pairs}))),overlap_folds=sum(bool(a&b) for a,b in pairs),
            unique_test_sets=len({frozenset(b) for a,b in pairs}),union_sizes=';'.join(map(str,sorted({len(a|b) for a,b in pairs}))),
            test_subjects_in_union=len(set().union(*(b for a,b in pairs)))))
    return results


def run(out,refresh=False):
    out.mkdir(parents=True,exist_ok=True); target=out/'metadata_columns.csv'
    if target.exists() and not refresh:raise FileExistsError(target)
    metadata=[];sources=[];data={}; info={}
    for path in SCORES+MANIFESTS:
        frame,enc=read_csv(ROOT/path);data[path]=frame
        schema(path,'行',frame.to_dict('records'),'CSV',f'文字コード {enc}',metadata,sources,frame.columns)
    w=openpyxl.load_workbook(ROOT/XLSX,read_only=True,data_only=True)
    xstats={}; paper_map={}
    for sh in w:
        header=[h if h is not None else f'列{i}_無見出し' for i,h in enumerate(next(sh.iter_rows(min_row=2,max_row=2,values_only=True)),1)]
        all_rows=list(sh.iter_rows(min_row=3,values_only=True)); keep=[x for x in all_rows if not missing(x[0])]
        schema(XLSX,sh.title,[dict(zip(header,row)) for row in keep],'Excel',f'2行目は見出し・末尾非被験者行{len(all_rows)-len(keep)}件を除く',metadata,sources,header)
        counts=[sum(v in ('○','〇','×') for v in x[1:26]) for x in keep]; nums=[sum(v in ('○','〇') for v in x[1:26]) for x in keep]
        assert all(len(x)==28 for x in keep)
        xstats[sh.title]=dict(n=len(keep),q_present=sum(counts),possible=len(keep)*25,score_count_disagrees=sum(x[26]!=n for n,x in zip(nums,keep)),
            score_times_four_disagrees=sum(x[27]!=4*n for n,x in zip(nums,keep)))
        if sh.title=='★考慮無し': paper_map={str(x[0]).strip():4*n for n,x in zip(nums,keep)}
    w.close(); info['excel']=xstats
    label_rows=pd.concat([data[p].iloc[:,:3].set_axis(['id','score','class'],axis=1) for p in SCORES]); label_rows.id=label_rows.id.astype(str).str.strip()
    legacy_join='20261023/oral_answer_paper_proxy/evaluate.py'
    tree=ast.parse((ROOT/legacy_join).read_text(encoding='utf-8')); keys=['WORKBOOK_NAMES','RAW_IDS']
    names,raw=[next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==key for t in n.targets)) for key in keys]
    official_link={code:paper_map[name] for name,code in zip(names,raw) if name in paper_map}
    pid_map=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text())
    official=data['20261109/two_hour_research_audit/score_regression/official_scores.csv'].set_index('participant_id').official_score
    schema(legacy_join,'Excel照合用の定数',[dict(被験者=name,source_id=code) for name,code in zip(names,raw)],'Python定数',
           'Excelの日本語表記と原識別子を照合。値そのものは出力しない',metadata,sources)
    discrepancy=[dict(participant_id=pid_map[code],excel_score=int(official_link[code]),original_score_csv=int(score),
                      current_official_score=float(official.loc[pid_map[code]]), class_csv=label)
                 for code,score,label in label_rows.itertuples(index=False,name=None)
                 if code in official_link and score!=official_link[code]]
    info['labels']=dict(n=len(label_rows),distinct_ids=label_rows.id.nunique(),excel_equal_spelling=int(label_rows.id.isin(paper_map).sum()),
               excel_joined_via_recorded_alias=int(label_rows.id.isin(official_link).sum()),
               score_disagreement=int((label_rows.id.map(official_link)!=label_rows.score).loc[label_rows.id.isin(official_link)].sum()),
               class_count=label_rows['class'].value_counts().to_dict(),
               per_source=[data[p].iloc[:,2].value_counts().to_dict() for p in SCORES],discrepancies=discrepancy)
    schema('20261022/onset_fluency_validation/private/id_map.json','匿名化対応',[dict(source_id=k,participant_id=v) for k,v in pid_map.items()],
           'JSON','実値は出力せず、動的キーを2列として棚卸し',metadata,sources)
    info['id_map']={'source_ids':len(pid_map),'distinct_anonymous_ids':len(set(pid_map.values()))}
    for path,desc in JSON_SOURCES.items():survey_json(path,json.loads((ROOT/path).read_text(encoding='utf-8-sig')),desc,metadata,sources)
    for pattern,desc in JSON_SERIES.items():
        paths=sorted(ROOT.glob(pattern));body=[json.loads(p.read_text(encoding='utf-8-sig')) for p in paths]
        info.setdefault('json_file_counts',{})[pattern]=len(paths)
        survey_json(pattern,body,desc,metadata,sources)
    primary=data[PRIV_MAN]; pilot=data[PILOT_MAN]
    relpaths=lambda z:{str(Path(p).resolve().relative_to(ROOT)) for p in z}
    orig=relpaths(primary.answer_audio); abase=relpaths(primary.normal_audio)
    info['primary_manifest']=dict(n=len(primary),participants=int(primary.participant_id.nunique()),n_unique_answers=len(orig),n_unique_baselines=len(abase),
         n_missing_audio=sum(not (ROOT/p).is_file() for p in orig|abase),sessions=primary.session_id.value_counts().to_dict(),
         question_links=primary.question_id.value_counts().to_dict(), duplicate_participant_question=int(primary.duplicated(['participant_id','question_id']).sum()),
         participants_with_6=int(primary.groupby('participant_id').size().eq(6).sum()), ids_match=int(primary.participant_id.isin(pid_map).sum()),
         answer_transcript_old20=sum((ROOT/p).with_suffix('.txt').is_file() for p in orig if p.startswith('audio_inputs/')),
         answer_transcript_new8=sum((ROOT/'20261019/comprehension_models/transcriptions/session1/text'/f'{Path(p).stem}.txt').is_file() for p in orig if not p.startswith('audio_inputs/')),
         label_matches=int(primary.participant_id.isin(label_rows.id).sum()))
    info['pilot_manifest']=dict(n=len(pilot),participants=pilot.pilot_id.nunique(),answer=int(pilot.question_id.str.fullmatch('q[1-6]').sum()),
        normal=int(pilot.question_id.eq('normal').sum()),n_missing_audio=sum(not (ROOT/p).is_file() for p in relpaths(pilot.path)),
        text_field_available=int((~pilot.transcript.map(missing)).sum()))
    tpath='20261019/comprehension_models/input_audio/inputs.csv'; t=data[tpath]; basedir=(ROOT/tpath).parent
    info['template_paths']={k:dict(n=len(t),resolvable=sum((basedir/str(v)).is_file() for v in t[k])) for k in ('answer_audio','normal_audio')}
    audits={}
    for path in ['20261013/continuous_speech_verification/audit_clip_index.csv','20261107/vad_listening_audit/reviewer/items.json']:
        t=data[path] if path.endswith('.csv') else pd.DataFrame(json.loads((ROOT/path).read_text(encoding='utf-8-sig')))
        audits[path]=dict(n=len(t),clips_exist=sum(((ROOT/path).parent/str(x)).is_file() for x in t.clip_file))
        if 'source_path' in t: audits[path]['source_paths_exist']=sum(Path(x).is_file() for x in t.source_path)
    info['clip_index_checks']=audits
    splits=[]
    for file,a,b in [('diagnosis/tables/fold_split_audit.csv','train_ids','test_ids'),('20261123/audio_subset_holdout/splits.csv','train_ids','test_ids'),
                     ('20261112/repeated_holdout22_6/splits.csv','train_people','test_people')]:
        for row in check_disjoint(data[file],'scope',a,b): splits.append(dict(source=file,**row))
    info['inventory_audio_path_count']=len(audio_paths(ROOT))
    collections=[('旧20名','audio_inputs',False),('新版2名','audio_inputs/新規',True),('追加8名','20261019/comprehension_models/input_audio',True),
        ('知識条件実験','20261013/audiofile',True),('外部ASCOE','20260831/ascoe_stage12/source',True),('別用途article','20260803/article',True),
        ('知識条件・監査切片','20261013/continuous_speech_verification/audit_clips',True),('VAD聴取確認用切片','20261107/vad_listening_audit/reviewer/clips',True)]
    for label,p,recursive in collections:
        d=ROOT/p
        if d.is_dir(): info.setdefault('collection_sidecars',{})[label]=dict(Counter(z.suffix.lower() for z in (d.rglob('*') if recursive else d.iterdir()) if z.is_file()))
    write(out/'metadata_columns.csv',metadata);write(out/'metadata_sources.csv',sources);write(out/'recorded_split_check.csv',splits)
    (out/'metadata_summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{len(metadata)} schema rows, {len(sources)} table/JSON sections; split checks: {splits}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT_OUT);p.add_argument('--refresh',action='store_true');a=p.parse_args();run(a.out,a.refresh)
