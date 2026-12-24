from sources import *
q=read(H/'設問別_日英用語.csv')
metrics=[]
for n in (20,50,100,200,500,1000,99999):
    keys={t for rr in rank.values() for t,j in rr.items() if j<=n}
    jp=[r['日本語'] for r in q if norm(r['日本語']) in keys]
    ext=[c['term'] for c in concepts if {norm(w) for w in [c['term'],*c['aliases']]}&keys]
    metrics.append(dict(各PDFの採用上限=n if n<99999 else '制限なし',重複を除く総語数=len(keys),指定日本語17表記=len(jp),別名込み32概念=len(ext),該当する日本語='、'.join(jp)))
save('上位語数と収録範囲',metrics)
print(metrics[:4])

