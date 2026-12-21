from audio import *
df=pd.read_csv(H/'tables/vad.csv')
df['done']=df.sha.apply(lambda h:(H/'cache/asr'/(h+'.json')).exists())
print(df.groupby('condition').done.agg(['sum','size']))
print(int(df.done.sum()),df.loc[df.done,'duration'].sum().round(),df.duration.sum().round())
print('partial',len(list((H/'cache').glob('*.part'))))
