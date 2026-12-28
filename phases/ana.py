import numpy as np,csv,sys,os,json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.linewidth':.6,'lines.linewidth':1,'legend.frameon':False,'font.family':'serif','mathtext.fontset':'cm'})
OUT=sys.argv[1]; res={}
Z={**np.load('runs_first.npz'),**np.load('runs_rerun.npz')}
for r in csv.DictReader(open('manifest_final.csv')):
    a=Z[r['seed']]
    v=dict(mq=a[:,7].mean(),mqraw=a[:,2].mean(),md=3*a[:,[14,21,28]].mean(),m4=a[:,[15,22,29]].mean(),m2=a[:,[14,21,28]].mean(),rho=a[:,4].mean(),W=a[:,6].mean(),P=a[:,5].mean(),E=a[:,0].mean(),n=len(a),
           h=a[:len(a)//2,7].mean()-a[len(a)//2:,7].mean(),hd=3*(a[:len(a)//2,[14,21,28]].mean()-a[len(a)//2:,[14,21,28]].mean()))
    res.setdefault((float(r['Jd']),int(r['L'])),[]).append(v)
tab={}
for k in sorted(res):
    ch=res[k]; row={}
    for q in ('mq','mqraw','md','rho','W','P','E','h','hd'):
        x=np.array([c[q] for c in ch]); row[q]=(x.mean(),x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan)
    row['chains']=len(ch); row['n']=ch[0]['n']
    row['U']=1-np.mean([c['m4'] for c in ch])/(3*np.mean([c['m2'] for c in ch])**2)
    tab[k]=row
    print(k,row['chains'],row['n'],' mQ2 %.5f(%.5f) raw %.5f(%.5f) mD2 %.6f(%.6f) rho %.5f W %.3f P %.3f E %.4f  halfdiff mq %.5f(%.5f) md %.5f(%.5f) U=%.3f'%(*row['mq'],*row['mqraw'],*row['md'],row['rho'][0],row['W'][0],row['P'][0],row['E'][0],*row['h'],*row['hd'],row['U']))
def fit(d,q,lmin,model):
    L=np.array([l for (dd,l) in tab if dd==d and l>=lmin and tab[dd,l]['chains']>1],float)
    y=np.array([tab[d,int(l)][q][0] for l in L]); e=np.array([tab[d,int(l)][q][1] for l in L])
    X=np.stack([f(L) for f in model],1); w=1/e
    c,_,_,_=np.linalg.lstsq(X*w[:,None],y*w,rcond=None); cov=np.linalg.inv((X*w[:,None]).T@(X*w[:,None]))
    chi=(((X@c-y)/e)**2).sum(); return c,np.sqrt(np.diag(cov)),chi,len(L)-len(c)
out={}
fig,ax=plt.subplots(1,2,figsize=(3.4,1.9)); ax[1].set_xscale('log'); ax[1].set_yscale('log')
for d,mk,col in ((-9.6,'o','C0'),(-7.2,'s','C3')):
    Ls=sorted(l for (dd,l) in tab if dd==d and tab[dd,l]['chains']>1)
    if not Ls: continue
    x=1/np.array(Ls,float)
    for j,q in enumerate(('mq','md')):
        ax[j].errorbar(x,[tab[d,l][q][0] for l in Ls],[tab[d,l][q][1] for l in Ls],fmt=mk,ms=3,color=col,mfc='w',label=f'$d={d}$')
        try:
            lm=Ls[0] if len(Ls)<4 else Ls[1]
            models={'lin':[lambda L:1+0*L,lambda L:1/L],'quad':[lambda L:1+0*L,lambda L:1/L,lambda L:1/L**2],'zero':[lambda L:1/L**2]}
            for name,m in models.items():
                lmn=Ls[0] if name!='lin' else lm
                if len([l for l in Ls if l>=lmn])<=len(m): continue
                c,e,chi,df=fit(d,q,lmn,m); out[f'{d},{q},{name}']=dict(c=list(c),e=list(e),chi2=chi,df=df,lmin=lmn)
                print(d,q,name,'Lmin',lmn,c,e,'chi2 %.1f/%d'%(chi,df))
            xx=np.linspace(0,x.max()*1.05,200)[1:]
            key='zero' if (d==-9.6 and q=='md') else 'quad' if f'{d},{q},quad' in out else 'lin'
            c=out[f'{d},{q},{key}']['c']; m=models[key]
            ax[j].plot(xx,sum(ci*f(1/xx) for ci,f in zip(c,m)),color=col,lw=.7)
        except Exception as ex: print('fit fail',d,q,ex)
ax[0].set_ylabel('$m_Q^2$'); ax[1].set_ylabel('$m_D^2$')
for a,l in zip(ax,'ab'): a.set_xlabel('$1/L$'); a.text(.86,.06,f'({l})',transform=a.transAxes)
ax[0].set_xlim(0,None); ax[0].set_ylim(0,0.065);ax[1].set_xlim(0.011,0.1);ax[1].set_ylim(3e-4,1);ax[1].set_xticks([1/72,1/36,1/18]);ax[1].set_xticklabels(['1/72','1/36','1/18']);ax[1].minorticks_off();ax[1].set_yscale('log'); pass
ax[1].legend(fontsize=6.5,loc='center left',bbox_to_anchor=(0,.6))
fig.tight_layout(pad=.4); fig.savefig(OUT+'/phases.pdf')
json.dump(dict(table={f'{k[0]},{k[1]}':v for k,v in tab.items()},fits=out),open(OUT+'/phase_numbers.json','w'),indent=1)
