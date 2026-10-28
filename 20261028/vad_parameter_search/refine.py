"""Outcome-informed local refinement; explicitly exploratory, not confirmatory."""
import search as s
import itertools
s.OUT=s.OUT/'refinement'
s.SHIFTS=[-2,-1.75,-1.5,-1.25,-1,-.75,-.5,-.25,0]
s.GAPS=[.10,.12,.15,.18,.20,.22,.25]
s.MINIMUMS=[.06,.08,.10,.12,.14]
s.GRID=[dict(setting=f's{i:03d}',shift_db=a,gap_seconds=b,min_speech_seconds=c)
        for i,(a,b,c) in enumerate(itertools.product(s.SHIFTS,s.GAPS,s.MINIMUMS))]
if __name__=='__main__':s.main()
