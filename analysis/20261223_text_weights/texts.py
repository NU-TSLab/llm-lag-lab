from results import *
def fmtq(w):
    return f'{w}:{100-w}'
def write_dialog(name,ans,kind,w=None,baseline=None):
    p,n,tie=vote(ans,32)
    wrong=np.flatnonzero(p!=y)
    lines=[f'# {name}｜誤分類した{len(wrong)}名・{6*len(wrong)}回答', '',kind,'',
      '筆記点の正解は1人に1つ。各回答の判定は6票の内訳であり、個々の回答の正誤を示さない。本文は難易度を求めた元の文字起こし。LLMに本文は渡さない。表記・認識誤りは修正していない。','',
      'S＝文章難易度、V＝専門語彙難易度（該当なしは0）。最多票が同数なら「中」。','',
      '被験者 | 筆記点 | 筆記区分 | 判定 | 票数（低／中／高）','---|---:|---|---|---']
    err=[]
    for j in wrong:
        votes='／'.join(map(str,n[j]))
        lines.append(f'{ids[j]} | {pts[j]} | {lab[y[j]]} | {lab[p[j]]} | {votes}'+('（同票）' if tie[j] else ''))
    for j in wrong:
        votes='／'.join(map(str,n[j]))
        lines+=['',f'## {ids[j]}｜筆記{pts[j]}点（{lab[y[j]]}）→ {lab[p[j]]}　低／中／高：{votes}','']
        if baseline is not None:
            bp=vote(baseline,32)[0]
            lines+=[f'同方式の60：40では「{lab[bp[j]]}」。','']
        for i in range(6*j,6*j+6):
            how='人手' if x.source[i]=='human' else '自動認識'
            a=lab[ans[i]]
            b=lab[baseline[i]] if baseline is not None else ''
            vv=f'{(w*s[i]+(100-w)*v[i])/10000:.4f}' if name.startswith('数式') and w is not None else ''
            extra=f'、加重値={vv}' if vv else ''
            ref0=f'、60：40では「{b}」' if b else ''
            lines+=[f'**{x.question_id[i]} → {a}**（S={s[i]/100:.2f}、V={v[i]/100:.2f}{extra}{ref0}、{how}）','',
                '> '+texts[i].replace('\n','\n> '),'']
            err.append(dict(被験者=ids[j],筆記点=pts[j],正解=lab[y[j]],最終判定=lab[p[j]],低中高の票数=votes,
               設問=x.question_id[i],回答の判定=a,同方式の60対40の回答判定=b,文章難易度=u[i,0],専門語彙難易度=u[i,1],数式の加重値=vv,文字起こし=how,本文=texts[i]))
    assert len(err)==len(wrong)*6
    with (H/(name+'.md')).open('x') as out:print('\n'.join(lines),file=out)
    save(name,err)
def all_solutions(name,grid,wins):
    rows=[]
    for w in wins:
        a=grid[w]
        pred=vote(a,32)[0]
        for i in range(192):
            j=i//6
            if y[j]==pred[j]:continue
            rows.append(dict(文章重み百分率=w,専門語彙重み百分率=100-w,被験者=ids[j],筆記点=pts[j],正解=lab[y[j]],最終判定=lab[pred[j]],設問=x.question_id[i],回答の判定=lab[a[i]],文章難易度=u[i,0],専門語彙難易度=u[i,1],文字起こし=x.source[i],本文=texts[i]))
    save(name+'_同率最高の誤分類全文',rows)
def make(name,grid):
    best,wins,cv,chosen=run(name,grid)
    sub='数式のみ、1％刻み。' if name=='数式' else 'LLMへの指示比率、10％刻み。'
    write_dialog(name+'_最高_誤分類全文',grid[best],sub+f'文章：専門語彙＝{fmtq(best)}。同率の場合はMacro-F1優先、次に60：40に近い比率を表示。',best,grid[60])
    all_solutions(name,grid,wins)
    write_dialog(name+'_LOPO_誤分類全文',cv_answers(grid,chosen),sub+'本人を外した31名で重みを選択。比率は同名のLOPO集計表を参照。',None,grid[60])
def cv_answers(grid,chosen):
    return np.concatenate([grid[w][j*6:j*6+6] for j,w in enumerate(chosen)])
if __name__=='__main__':
    if 'arithmetic' in sys.argv:
        exact()
        make('数式',{w:arithmetic(F(w,100)) for w in range(101)})
        write_dialog('従来LLM_誤分類全文',old,'従来の6：4指示、保存済みの192回答。')
    if 'llm' in sys.argv:
        d=incoming()
        assert len(d)==11
        make('LLM',d)

