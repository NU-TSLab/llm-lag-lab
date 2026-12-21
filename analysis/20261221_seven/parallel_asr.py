"""Optional second worker pool. Publish via an atomic link, leaving existing results intact."""
from audio import *
from faster_whisper import WhisperModel
from concurrent.futures import ThreadPoolExecutor
fw=WhisperModel(str(MODEL),device='cpu',compute_type='int8',cpu_threads=3,num_workers=4,local_files_only=True)
def one(row):
    i,cond,n,t,p,h=row
    assert sha(p)==h
    dest=H/'cache/asr'/(h+'.json')
    if dest.exists():return
    seg,_=fw.transcribe(str(p),language='ja',task='transcribe',beam_size=1,word_timestamps=True,vad_filter=False,condition_on_previous_text=False,temperature=0.)
    w=[[a.word,a.start,a.end,a.probability] for x in seg for a in x.words or []]
    temp=H/'cache'/(h+'.part')
    with temp.open('x') as f:json.dump(w,f,ensure_ascii=False)
    try:os.link(temp,dest)
    except FileExistsError:pass
rows=list(paths())[::-1][:185]
start=time.monotonic()
with ThreadPoolExecutor(4) as pool:
    for k,_ in enumerate(pool.map(one,rows),1):
        if k%10==0:print(k,round(time.monotonic()-start),flush=True)
