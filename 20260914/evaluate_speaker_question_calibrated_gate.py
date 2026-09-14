#!/usr/bin/env python3
"""Speaker/question correction, probability calibration and gated fusion.

Evaluation unit is an answer, while every answer inherits its participant's
score-derived label. All supervised choices are nested inside outer participant
LOPO. The held participant's normal voice is permitted as inference-time,
label-free reference data.
"""
from __future__ import annotations
from pathlib import Path
import json, re
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, log_loss)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "speaker_question_calibrated_gate"
LABELS = np.array(["低", "中", "高"])
TEXT = ["sentence_score", "vocabulary_score"]
AUDIO = ["response_onset_latency_seconds", "internal_pause_over_0_5_per_minute",
         "internal_speech_ratio", "continuous_speech_mean_seconds"]
CS = (.03, .1, .3, 1.)
SR, FRAME, HOP = 16000, 512, 160


def spans(mask):
    d = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def clean_mask(mask, min_speech=.10, fill_gap=.15):
    x = mask.copy(); ms = round(min_speech * SR / HOP); fg = round(fill_gap * SR / HOP)
    for s, e in spans(x):
        if e - s < ms: x[s:e] = False
    for s, e in spans(~x):
        if s > 0 and e < len(x) and e - s < fg: x[s:e] = True
    return x


def extract_normal(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP, center=True)[0]
    db = 20 * np.log10(rms + 1e-10)
    noise, speech = np.percentile(db, [10, 90])
    active = clean_mask(db > max(noise + .35 * (speech - noise), db.max() - 30))
    ss = spans(active)
    if not ss: return {x: np.nan for x in AUDIO}
    first, last = ss[0][0], ss[-1][1]
    pauses = np.array([(e-s)*HOP/SR for s, e in spans(~active)
                       if s >= first and e <= last and s > first and e < last])
    utter = np.array([(e-s)*HOP/SR for s, e in ss])
    span = max((last-first)*HOP/SR, 1e-9); pause_seconds = pauses.sum()
    return dict(response_onset_latency_seconds=first*HOP/SR,
                internal_pause_over_0_5_per_minute=np.sum(pauses > .5)/(span/60),
                internal_speech_ratio=max(0, 1-pause_seconds/span),
                continuous_speech_mean_seconds=utter.mean())


def classifier(c):
    return make_pipeline(SimpleImputer(strategy="median"), RobustScaler(),
                         LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=42))


def aligned(m, x):
    raw = m.predict_proba(x); out = np.zeros((len(x), 3))
    for j, lab in enumerate(m.classes_): out[:, np.where(LABELS == lab)[0][0]] = raw[:, j]
    return out


def base_audio_frame(data, mode, train):
    a = data[AUDIO].to_numpy(float)
    n = data[[f"normal_{x}" for x in AUDIO]].to_numpy(float)
    if mode == "raw": z = a
    elif mode == "difference": z = a-n
    elif mode == "relative":
        floor = np.maximum(np.nanmedian(np.abs(train[[f"normal_{x}" for x in AUDIO]].to_numpy(float)), axis=0)*.1, 1e-3)
        z = (a-n)/(np.abs(n)+floor)
    elif mode == "standardized_difference":
        tn = train[[f"normal_{x}" for x in AUDIO]].to_numpy(float)
        scale = np.nanpercentile(tn, 75, axis=0)-np.nanpercentile(tn, 25, axis=0)
        scale[scale < 1e-6] = 1.
        z = (a-n)/scale
    else: raise ValueError(mode)
    return pd.DataFrame(z, index=data.index, columns=AUDIO)


def audio_features(train, test, mode, question_correct):
    tr = base_audio_frame(train, mode, train); te = base_audio_frame(test, mode, train)
    if question_correct:
        for q in sorted(train.question_id.unique()):
            ix = train.question_id.eq(q); med = tr.loc[ix].median(); iqr = tr.loc[ix].quantile(.75)-tr.loc[ix].quantile(.25)
            iqr = iqr.mask(iqr.abs() < 1e-6, 1.)
            tr.loc[ix] = (tr.loc[ix]-med)/iqr
            jx = test.question_id.eq(q); te.loc[jx] = (te.loc[jx]-med)/iqr
    return tr, te


def fit_predict(train, test, kind, c, mode="raw", question_correct=False):
    if kind == "text": xt, xv = train[TEXT], test[TEXT]
    else: xt, xv = audio_features(train, test, mode, question_correct)
    return aligned(classifier(c).fit(xt, train.true_label), xv)


def inner_oof(data, kind, c, mode="raw", question_correct=False):
    parts=[]
    for pid in sorted(data.participant_id.unique()):
        tr=data[data.participant_id != pid]; va=data[data.participant_id == pid]
        p=fit_predict(tr,va,kind,c,mode,question_correct)
        parts.append(pd.DataFrame({"idx":va.index,"participant_id":pid,"y":va.true_label,"p":list(p)}))
    z=pd.concat(parts).sort_values("idx")
    return np.stack(z.p),z.y.to_numpy(),z.participant_id.to_numpy()


def met(y,p):
    pred=LABELS[p.argmax(1)]
    return {"accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,labels=LABELS,average="macro",zero_division=0)),
            "log_loss":float(log_loss(y,p,labels=LABELS)),"brier":float(np.mean(np.sum((p-np.eye(3)[[np.where(LABELS==v)[0][0] for v in y]])**2,axis=1))),
            "confusion_matrix":confusion_matrix(y,pred,labels=LABELS).tolist(),"correct":int(np.sum(y==pred)),"total":len(y)}


def ece(y,p,bins=5):
    pred=p.argmax(1); conf=p.max(1); truth=np.array([np.where(LABELS==v)[0][0] for v in y]); val=0.
    for lo,hi in zip(np.linspace(0,1,bins+1)[:-1],np.linspace(0,1,bins+1)[1:]):
        ix=(conf>=lo)&((conf<hi) if hi<1 else (conf<=hi))
        if ix.any(): val += ix.mean()*abs((pred[ix]==truth[ix]).mean()-conf[ix].mean())
    return float(val)


def temp_apply(p,t):
    z=np.log(np.clip(p,1e-12,1))/t; z-=z.max(1,keepdims=True); z=np.exp(z); return z/z.sum(1,keepdims=True)


def fit_calibrator(method,p,y):
    yi=np.array([np.where(LABELS==v)[0][0] for v in y])
    if method=="none": return (method,None)
    if method=="temperature":
        o=minimize_scalar(lambda t:log_loss(y,temp_apply(p,t),labels=LABELS),bounds=(.35,4.),method="bounded")
        return (method,float(o.x))
    m=LogisticRegression(C=.1,class_weight="balanced",max_iter=5000,random_state=42)
    m.fit(np.log(np.clip(p,1e-8,1)),yi); return (method,m)


def cal_apply(cal,p):
    if cal[0]=="none": return p
    if cal[0]=="temperature": return temp_apply(p,cal[1])
    raw=cal[1].predict_proba(np.log(np.clip(p,1e-8,1))); out=np.zeros_like(p)
    for j,c in enumerate(cal[1].classes_): out[:,c]=raw[:,j]
    return out


def choose_calibration(p,y,pids):
    methods=("none","temperature","logistic") ; scores={m:[] for m in methods}
    for held in sorted(set(pids)):
        tr=pids!=held; va=~tr
        for m in methods: scores[m].append((va,cal_apply(fit_calibrator(m,p[tr],y[tr]),p[va])))
    best=None
    for m in methods:
        pc=np.zeros_like(p)
        for ix,q in scores[m]: pc[ix]=q
        mm=met(y,pc); mm["ece"]=ece(y,pc)
        key=(-mm["log_loss"],-mm["brier"],-mm["ece"],m=="none")
        if best is None or key>best[0]:best=(key,m,pc,mm)
    return best[1],best[2],best[3],fit_calibrator(best[1],p,y)


def choose_c_and_cal(data,kind,mode="raw",question_correct=False):
    best=None
    for c in CS:
        p,y,pids=inner_oof(data,kind,c,mode,question_correct)
        cm,pc,calmet,cal=choose_calibration(p,y,pids)
        mm=met(y,pc); key=(mm["macro_f1"],mm["balanced_accuracy"],-mm["log_loss"],-abs(np.log10(c)+1))
        if best is None or key>best[0]:best=(key,c,pc,y,pids,cm,cal,calmet)
    return best[1:]


def entropy(p): return -np.sum(p*np.log(np.clip(p,1e-12,1)),axis=1)/np.log(3)
def margin(p): return np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2]


def choose_fusion_gate(y,pt,pa):
    bestf=None
    for alpha in np.linspace(0,1,11):
        p=(1-alpha)*pt+alpha*pa; m=met(y,p); key=(m["macro_f1"],m["balanced_accuracy"],m["accuracy"],-alpha)
        if bestf is None or key>bestf[0]:bestf=(key,float(alpha),m)
    candidates=[("none",2.,2.,0.,pt,np.zeros(len(y),bool))]
    eh,am=entropy(pt),margin(pa)
    for uf in (.25,.5,.75,1.):
      ht=float(np.quantile(eh,1-uf))
      for rf in (.25,.5,.75,1.):
       at=float(np.quantile(am,1-rf))
       for alpha in (.25,.5,.75,1.):
        use=(eh>=ht)&(am>=at); p=pt.copy();p[use]=(1-alpha)*pt[use]+alpha*pa[use]
        candidates.append(("selective",ht,at,alpha,p,use))
    bestg=None; textok=LABELS[pt.argmax(1)]==y
    for kind,ht,at,alpha,p,use in candidates:
        m=met(y,p); ok=LABELS[p.argmax(1)]==y; worsened=np.sum(textok&~ok)
        key=(m["macro_f1"],m["balanced_accuracy"],m["accuracy"],-worsened,-use.mean(),-alpha)
        if bestg is None or key>bestg[0]:bestg=(key,kind,ht,at,float(alpha),m,use)
    return bestf[1:],bestg[1:]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    normals=[]
    for f in sorted((ROOT/"audio_inputs/normal").glob("*.wav")):
        pid=re.sub(r"_(?:normal|noraml).*$","",f.stem); normals.append({"participant_id":pid,"normal_audio_file":f.name,**extract_normal(f)})
    normal=pd.DataFrame(normals).rename(columns={x:f"normal_{x}" for x in AUDIO})
    normal.to_csv(OUT/"normal_refined_features_20.csv",index=False,encoding="utf-8-sig")
    text=pd.read_csv(ROOT/"20260810/best_model_predictions_all_120_answers.csv",encoding="utf-8-sig")
    text["response_id"]=text.audio_file.str.replace(r"\.wav$","",regex=True)
    audio=pd.read_csv(ROOT/"20260911/participant_level_revalidation/refined_fluency_features_120.csv",encoding="utf-8-sig")
    data=text[["response_id","audio_file","participant_id","question_no","true_label",*TEXT]].merge(audio[["response_id","question_id",*AUDIO]],on="response_id",validate="one_to_one").merge(normal,on="participant_id",validate="many_to_one").reset_index(drop=True)
    assert len(data)==120 and data.participant_id.nunique()==20 and len(normal)==20
    conditions=[(m,q) for m in ("raw","difference","relative","standardized_difference") for q in (False,True)]
    rows=[];folds=[]
    for no,held in enumerate(sorted(data.participant_id.unique()),1):
      tr=data[data.participant_id!=held];te=data[data.participant_id==held]
      ct,pt,y,pids,tcalm,tcal,tcalcv=choose_c_and_cal(tr,"text")
      text_outer=cal_apply(tcal,fit_predict(tr,te,"text",ct))
      options=[]
      for mode,qcorr in conditions:
        ca,pa,ya,apids,acalm,acal,acalcv=choose_c_and_cal(tr,"audio",mode,qcorr);assert np.array_equal(y,ya)
        fusion,gate=choose_fusion_gate(y,pt,pa)
        options.append({"mode":mode,"question_correct":qcorr,"ca":ca,"pa":pa,"acal_method":acalm,"acal":acal,"acalcv":acalcv,"fusion":fusion,"gate":gate})
      # Select preprocessing using inner fusion, then fewer corrections on ties.
      chosen=max(options,key=lambda o:(o["fusion"][1]["macro_f1"],o["fusion"][1]["balanced_accuracy"],o["fusion"][1]["accuracy"],-o["question_correct"],o["mode"]=="raw"))
      for opt in options:
        raw_outer=fit_predict(tr,te,"audio",opt["ca"],opt["mode"],opt["question_correct"]);audio_outer=cal_apply(opt["acal"],raw_outer)
        alpha=opt["fusion"][0]; fused=(1-alpha)*text_outer+alpha*audio_outer
        for i,(_,r) in enumerate(te.iterrows()):
          for method,p in (("text_only",text_outer[i]),(f"fusion_{opt['mode']}_q{int(opt['question_correct'])}",fused[i])):
            pred=LABELS[p.argmax()];rows.append({"method":method,"response_id":r.response_id,"participant_id":held,"question_id":r.question_id,"true_label":r.true_label,"prediction":pred,"correct":pred==r.true_label,"audio_used":method!="text_only" and alpha>0,**{f"prob_{lab}":float(p[j]) for j,lab in enumerate(LABELS)}})
      opt=chosen;ao=cal_apply(opt["acal"],fit_predict(tr,te,"audio",opt["ca"],opt["mode"],opt["question_correct"]))
      alpha=opt["fusion"][0];fo=(1-alpha)*text_outer+alpha*ao
      kind,ht,at,ga,gm,guse=opt["gate"];use=(entropy(text_outer)>=ht)&(margin(ao)>=at) if kind!="none" else np.zeros(len(te),bool);go=text_outer.copy();go[use]=(1-ga)*text_outer[use]+ga*ao[use]
      for i,(_,r) in enumerate(te.iterrows()):
       for method,p,u in (("nested_selected_fusion",fo[i],alpha>0),("nested_selected_gate",go[i],use[i])):
        pred=LABELS[p.argmax()];rows.append({"method":method,"response_id":r.response_id,"participant_id":held,"question_id":r.question_id,"true_label":r.true_label,"prediction":pred,"correct":pred==r.true_label,"audio_used":bool(u),**{f"prob_{lab}":float(p[j]) for j,lab in enumerate(LABELS)}})
      folds.append({"participant_id":held,"text_C":ct,"text_calibration":tcalm,"selected_speaker_mode":opt["mode"],"selected_question_correction":opt["question_correct"],"audio_C":opt["ca"],"audio_calibration":opt["acal_method"],"fusion_alpha":alpha,"gate_kind":kind,"gate_text_entropy_threshold":ht,"gate_audio_margin_threshold":at,"gate_alpha":ga})
      print(f"outer {no}/20 {held}: {opt['mode']} q={int(opt['question_correct'])}",flush=True)
    pred=pd.DataFrame(rows).drop_duplicates(["method","response_id"]);pred.to_csv(OUT/"all_answer_predictions.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(folds).to_csv(OUT/"outer_selected_conditions.csv",index=False,encoding="utf-8-sig")
    results={}
    for m,g in pred.groupby("method"):
        p=g[[f"prob_{lab}" for lab in LABELS]].to_numpy(float)
        results[m]=met(g.true_label.to_numpy(),p);results[m]["ece_5bin"]=ece(g.true_label.to_numpy(),p)
    summary=pd.DataFrame([{"method":m,**{k:v for k,v in z.items() if k not in ("confusion_matrix",)}} for m,z in results.items()]).sort_values(["macro_f1","accuracy"],ascending=False)
    summary.to_csv(OUT/"method_summary.csv",index=False,encoding="utf-8-sig")
    (OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    best=summary.iloc[0]; base=summary[summary.method=="text_only"].iloc[0]
    b=pred[pred.method=="text_only"].set_index("response_id");z=pred[pred.method==best.method].set_index("response_id");ids=sorted(b.index)
    bok=b.loc[ids].correct.to_numpy(bool);zok=z.loc[ids].correct.to_numpy(bool)
    delta=pd.DataFrame({"participant_id":b.loc[ids].participant_id,"delta":zok.astype(float)-bok.astype(float)}).groupby("participant_id").delta.mean().to_numpy()
    rng=np.random.default_rng(20260914);boot=delta[rng.integers(0,len(delta),(100000,len(delta)))].mean(1)
    improved=int(np.sum(~bok&zok));worsened=int(np.sum(bok&~zok));ci=np.quantile(boot,[.025,.975])
    q=(pred.assign(correct_int=pred.correct.astype(int)).groupby(["method","question_id"]).correct_int.mean().unstack(0))
    q.to_csv(OUT/"accuracy_by_question.csv",encoding="utf-8-sig")
    fig,axes=plt.subplots(1,3,figsize=(11,3.5),constrained_layout=True)
    show=["text_only","nested_selected_fusion","nested_selected_gate"]
    for ax,name in zip(axes,show):
        cm=np.asarray(results[name]["confusion_matrix"]);ax.imshow(cm,cmap="Blues",vmin=0,vmax=30)
        for i in range(3):
            for j in range(3):ax.text(j,i,str(cm[i,j]),ha="center",va="center")
        ax.set(title=f"{name}\n{results[name]['accuracy']:.1%}",xlabel="Predicted",ylabel="True",xticks=range(3),yticks=range(3),xticklabels=LABELS,yticklabels=LABELS)
    fig.savefig(OUT/"main_confusion_matrices.png",dpi=180);plt.close(fig)
    report=f"""# 話者差・質問差補正、確率校正、音声利用条件の検証

## 方法

120回答を回答単位で予測し、外側LOPOでは評価者1名の6回答を学習から完全に除外した。基準音声20件は回答音声と同じVAD定義で再抽出した。話者補正は無補正、基準との差、安定化相対差、基準音声分布で尺度化した差、質問補正はなし／学習者だけから求めた質問内中央値・IQR補正を比較した。正則化、補正条件、確率校正（なし、Temperature scaling、低自由度ロジスティック校正）、融合重み、選択ゲートは内側LOPOだけで決めた。

基準音声は推論時に利用可能なラベルなし個人情報として評価者本人のものを用いたが、評価者の正解ラベルは全選択処理から除外した。

## 結果

テキスト単独はAccuracy {base.accuracy:.1%}、Macro-F1 {base.macro_f1:.3f}だった。全条件中の最高結果は`{best.method}`でAccuracy {best.accuracy:.1%}、Macro-F1 {best.macro_f1:.3f}だった。テキストから改善{improved}回答、悪化{worsened}回答、差の参加者クラスターブートストラップ95%区間は{ci[0]:.3f}～{ci[1]:.3f}だった。

補正条件を固定した比較では、無補正・質問補正なし、話者差、相対差、標準化差と質問補正の組合せをすべて記録した。各条件の全数値は`method_summary.csv`、120回答の確率・正誤は`all_answer_predictions.csv`、質問別精度は`accuracy_by_question.csv`に保存した。

## 注意

各回答の正解は独立に採点された回答理解度ではなく、被験者のテスト点数由来ラベルである。本結果は「1回答から被験者の総合理解度を推定する」補助分析である。また、補正条件を現在の20名内で内側選択しているため、外側予測は情報漏洩を防いでいるが、研究上の最終確証には固定仕様を新規参加者へ適用する必要がある。
"""
    (OUT/"検証結果と考察.md").write_text(report,encoding="utf-8")
    print(summary.to_string(index=False),flush=True)

if __name__=="__main__": main()
