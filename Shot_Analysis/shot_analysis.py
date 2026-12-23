"""Shot validation analysis (basketball shot detection thesis).

Usage:  python shot_analysis.py Shot_Validation_Log.xlsx
Reads the 'Shot Log' sheet and prints/saves every figure used in Section 4.3.
Requires: Python 3, openpyxl, numpy, scipy.

Definitions
  TP  matched shot: AI Detected = Y and Real Shot = Y
  FP  false detection: AI Detected = Y and Real Shot = N
  FN  missed shot: AI Detected = N and Real Shot = Y
  Wilson 95% CI: Wilson (1927) score interval for a proportion
  Majority baseline: accuracy of always predicting the most common true class
  Cohen's kappa: (observed - chance agreement) / (1 - chance agreement)
"""
import sys, json, math, collections
import os
import openpyxl
# Uses the file given on the command line, otherwise Shot_Validation_Log.xlsx
# in the same folder as this script (so the VS Code Run button works).
HERE=os.path.dirname(os.path.abspath(__file__))
LOG=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'Shot_Validation_Log.xlsx')
def load(path):
    ws=openpyxl.load_workbook(path,data_only=True)['Shot Log']
    hdr=[c.value for c in ws[1]]
    return [dict(zip(hdr,r)) for r in ws.iter_rows(min_row=2,values_only=True) if any(c is not None for c in r[:11])]
from scipy import stats
import numpy as np
rows=[r for r in load(LOG) if r['AI Detected?'] in('Y','N') and r['Real Shot?'] in('Y','N')]
TP=[r for r in rows if r['AI Detected?']=='Y' and r['Real Shot?']=='Y']
FP=[r for r in rows if r['AI Detected?']=='Y' and r['Real Shot?']=='N']
FN=[r for r in rows if r['AI Detected?']=='N' and r['Real Shot?']=='Y']
def wilson(k,n,z=1.959964):
    if n==0: return (float('nan'),)*2
    p=k/n; d=1+z*z/n
    c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h
def pct(k,n): 
    lo,hi=wilson(k,n); return dict(k=k,n=n,p=100*k/n,lo=100*lo,hi=100*hi)
def binom_p(k,n,p0,alt='two-sided'): return stats.binomtest(k,n,p0,alternative=alt).pvalue
def f1(p,r): return 2*p*r/(p+r) if p+r else 0
S={}
S['rows_total']=len(rows)
S['TP'],S['FP'],S['FN']=len(TP),len(FP),len(FN)
S['detections']=len(TP)+len(FP); S['real']=len(TP)+len(FN)
S['precision']=pct(len(TP),len(TP)+len(FP)); S['recall']=pct(len(TP),len(TP)+len(FN))
P=len(TP)/(len(TP)+len(FP)); R=len(TP)/(len(TP)+len(FN)); S['F1']=100*f1(P,R)
dup=sum(1 for r in FP if r['Error Cause']=='Duplicate'); pif=sum(1 for r in FP if r['Error Cause']=='Ball passes in front of rim')
S['FP_dup']=dup; S['FP_pass']=pif
S['precision_excl_dup']=pct(len(TP),len(TP)+pif)
S['f1_excl_dup']=100*f1(len(TP)/(len(TP)+pif),R)
# outcome among detected real shots
oc=sum(1 for r in TP if r['AI Outcome']==r['True Outcome'])
S['outcome']=pct(oc,len(TP))
nmiss=sum(1 for r in TP if r['True Outcome']=='Miss'); nmake=len(TP)-nmiss
S['outcome_baseline']=pct(nmiss,len(TP))   # always 'Miss'
S['outcome_p_vs_50']=binom_p(oc,len(TP),0.5)
S['outcome_p_vs_base']=binom_p(oc,len(TP),nmiss/len(TP))
S['outcome_p_vs_80']=binom_p(oc,len(TP),0.8,'less')
cm={(a,t):sum(1 for r in TP if r['AI Outcome']==a and r['True Outcome']==t) for a in('Make','Miss') for t in('Make','Miss')}
S['cm_outcome']={f'{a}|{t}':v for (a,t),v in cm.items()}
mk_p=cm[('Make','Make')]/(cm[('Make','Make')]+cm[('Make','Miss')]); mk_r=cm[('Make','Make')]/(cm[('Make','Make')]+cm[('Miss','Make')])
ms_p=cm[('Miss','Miss')]/(cm[('Miss','Miss')]+cm[('Miss','Make')]); ms_r=cm[('Miss','Miss')]/(cm[('Miss','Miss')]+cm[('Make','Miss')])
S['make']=dict(p=100*mk_p,r=100*mk_r,f1=100*f1(mk_p,mk_r)); S['miss']=dict(p=100*ms_p,r=100*ms_r,f1=100*f1(ms_p,ms_r))
n=len(TP); po=oc/n; pe=sum((sum(cm[(a,t)] for t in('Make','Miss'))/n)*(sum(cm[(x,a)] for x in('Make','Miss'))/n) for a in('Make','Miss'))
S['kappa_outcome']=(po-pe)/(1-pe)
# type
cl=[r for r in TP if r['AI Type'] in('2PT','3PT')]
tc=sum(1 for r in cl if r['AI Type']==r['True Type'])
S['type_classified']=pct(tc,len(cl)); S['type_all_detected']=pct(tc,len(TP))
n2=sum(1 for r in cl if r['True Type']=='2PT'); S['type_baseline_classified']=pct(n2,len(cl))
n2all=sum(1 for r in TP if r['True Type']=='2PT'); S['type_baseline_all']=pct(n2all,len(TP))
S['type_p_vs_50']=binom_p(tc,len(cl),0.5); S['type_p_vs_base']=binom_p(tc,len(cl),n2/len(cl))
S['type_p_less_base']=binom_p(tc,len(cl),n2/len(cl),'less')
tcm={(a,t):sum(1 for r in TP if r['AI Type']==a and r['True Type']==t) for a in('2PT','3PT','Unclassified') for t in('2PT','3PT')}
S['cm_type']={f'{a}|{t}':v for (a,t),v in tcm.items()}
nn=len(cl); pot=tc/nn
pet=sum((sum(tcm[(a,t)] for t in('2PT','3PT'))/nn)*(sum(tcm[(x,a)] for x in('2PT','3PT'))/nn) for a in('2PT','3PT'))
S['kappa_type']=(pot-pet)/(1-pet)
S['unclassified_TP']=pct(sum(1 for r in TP if r['AI Type']=='Unclassified'),len(TP))
S['unclassified_all']=pct(sum(1 for r in TP+FP if r['AI Type']=='Unclassified'),len(TP)+len(FP))
# 3PT recall/precision at type level among classified
for t in('2PT','3PT'):
    ai=sum(1 for r in cl if r['AI Type']==t); ok=sum(1 for r in cl if r['AI Type']==t and r['True Type']==t); tr=sum(1 for r in cl if r['True Type']==t)
    S['type_'+t]=dict(ai=ai,ok=ok,true=tr,prec=100*ok/ai if ai else None,rec=100*ok/tr if tr else None)
# end to end
fully=sum(1 for r in TP if r['Result']=='Correct'); S['fully']=pct(fully,len(TP)+len(FN))
S['fully_given_detected']=pct(fully,len(TP))
# result counts
S['results']=dict(collections.Counter(r['Result'] for r in rows))
# per four classes
cls={}
real=TP+FN
for t in('2PT','3PT'):
    for o in('Make','Miss'):
        nreal=sum(1 for r in real if r['True Type']==t and r['True Outcome']==o)
        det=[r for r in TP if r['True Type']==t and r['True Outcome']==o]
        ok=sum(1 for r in det if r['AI Type']==t and r['AI Outcome']==o)
        pred=sum(1 for r in TP+FP if r['AI Type']==t and r['AI Outcome']==o)
        unc=sum(1 for r in det if r['AI Type']=='Unclassified')
        prec=ok/pred if pred else 0; rec=ok/nreal if nreal else 0
        cls[f'{t} {o}']=dict(n=nreal,detected=len(det),tp=ok,pred=pred,prec=100*prec,rec=100*rec,f1=100*f1(prec,rec),unc=unc,unc_pct=100*unc/len(det) if det else None)
S['classes']=cls
tot_pred=sum(c['pred'] for c in cls.values()); tot_ok=sum(c['tp'] for c in cls.values())
S['class_macro_f1']=float(np.mean([c['f1'] for c in cls.values()]))
# errors
S['fn_causes']=dict(collections.Counter(r['Error Cause'] or 'No cause recorded' for r in FN))
S['fp_causes']=dict(collections.Counter(r['Error Cause'] for r in FP))
S['tp_err_causes']=dict(collections.Counter(r['Error Cause'] for r in TP if r['Error Cause']))
# wrong type among TP classified: wrong person tracked
wt=[r for r in TP if r['Result'] in('Wrong type','Wrong type & outcome')]
S['wrong_type_n']=len(wt); S['wrong_type_wrongperson']=sum(1 for r in wt if r['Error Cause']=='Wrong person tracked')
json.dump(S,open(os.path.join(HERE,'results.json'),'w'),indent=1,default=float)
def show(k,v): print(k,json.dumps(v,default=lambda x:round(float(x),4)) if isinstance(v,(dict,list)) else v)
for k,v in S.items(): show(k,v)
