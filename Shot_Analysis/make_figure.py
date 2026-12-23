import json, os, matplotlib
matplotlib.use('Agg')
HERE=os.path.dirname(os.path.abspath(__file__))
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams['font.family']='serif'; plt.rcParams['hatch.linewidth']=0.8
d=json.load(open(os.path.join(HERE,'results.json'))); r=d['results']
a=[("Missed by system",r['Missed shot']),("Unclassified, outcome right",r['Unclassified, outcome right']),
("Unclassified, outcome wrong",r['Unclassified, outcome wrong']),("Correct (type and outcome)",r['Correct']),
("Wrong outcome",r['Wrong outcome']),("Wrong type",r['Wrong type']),("Wrong type and outcome",r['Wrong type & outcome'])]
a.sort(key=lambda x:-x[1])
fn=d['fn_causes']; fp=d['fp_causes']
b=[(k if k!="Ball didn't overlap with rim" else "Ball did not overlap rim",v,'Missed shot') for k,v in fn.items()]+[(k,v,'False detection') for k,v in fp.items()]
b.sort(key=lambda x:-x[1])
fig,ax=plt.subplots(1,2,figsize=(7.2,3.7),gridspec_kw={'width_ratios':[1,1.05]})
y=range(len(a))[::-1]
for yi,(k,v) in zip(y,a):
    ax[0].barh(yi,v,color='black' if k.startswith('Correct') else '#9a9a9a',height=.65)
    ax[0].text(v+3,yi,f"{v} ({v/d['real']*100:.0f}%)",va='center',fontsize=8)
ax[0].set_yticks(list(y)); ax[0].set_yticklabels([k for k,_ in a],fontsize=8)
ax[0].set_xlim(0,155); ax[0].set_title(f"a  Outcome of the {d['real']} real shots",loc='left',fontsize=9,fontweight='bold')
y=range(len(b))[::-1]
for yi,(k,v,t) in zip(y,b):
    ax[1].barh(yi,v,color='#6e6e6e' if t=='Missed shot' else 'white',edgecolor='black',hatch=None if t=='Missed shot' else '///',height=.65,linewidth=.8)
    ax[1].text(v+2,yi,str(v),va='center',fontsize=8)
ax[1].set_yticks(list(y)); ax[1].set_yticklabels([k for k,_,_ in b],fontsize=8)
ax[1].set_xlim(0,95); ax[1].set_title("b  Recorded error causes",loc='left',fontsize=9,fontweight='bold')
ax[1].legend(handles=[Patch(fc='#6e6e6e',ec='black',label='Missed shots (n = %d)'%d['FN']+''),Patch(fc='white',ec='black',hatch='///',label='False detections (n = %d)'%d['FP']+'')],fontsize=7.5,frameon=False,loc='upper right',bbox_to_anchor=(1.0,-0.2))
for x in ax:
    for s in ('top','right'): x.spines[s].set_visible(False)
    x.set_xlabel("Number of shots",fontsize=8); x.tick_params(axis='x',labelsize=8)
plt.tight_layout(); plt.savefig(os.path.join(HERE,'figure.png'),dpi=300)
