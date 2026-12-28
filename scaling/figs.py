import analyze as A, numpy as np, sys, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
pv=A.pv; OUT=sys.argv[1]
plt.rcParams.update({'font.size':8,'axes.linewidth':.6,'lines.linewidth':1,'legend.frameon':False,'font.family':'serif','mathtext.fontset':'cm'})
g=A.build(verbose=False); d0=pv.d0[1.2]
Ls=[12,18,24,30,36,48,60,72]; cm=plt.cm.viridis(np.linspace(0,.92,len(Ls)))
fr=pv.frame(g,lmin=12,lmax=72,channels='W'); p,t,df,e=pv.solve(fr); dc=d0+p[0]; y=p[1]
res={'W12':dict(dc=dc,dce=e[0],y=y,ye=e[1],chi2=t,df=df)}
fig,ax=plt.subplots(1,3,figsize=(7.0,2.25))
for L,c in zip(Ls,cm):
    v=g[1.2,3,L]; dl=0.125*(12/L)**1.55; x=np.linspace(-dl,dl,41)
    r=np.array([pv.evalpoly(v,xx) for xx in x]); m=r[:,0,0]; s=r[:,1:,0].std(1,ddof=1)
    ax[0].fill_between(d0+x,m-s,m+s,color=c,alpha=.35,lw=0); ax[0].plot(d0+x,m,color=c,label=f'{L}')
    xs=(d0+x-dc)*(L/12)**y
    ax[1].fill_between(xs,m-s,m+s,color=c,alpha=.35,lw=0); ax[1].plot(xs,m,color=c)
ax[0].axvline(dc,color='k',ls=':',lw=.6); ax[0].set_xlim(-8.40,-8.325); ax[0].set_xlabel('$d$'); ax[0].set_ylabel('$W$'); ax[0].legend(title='$L$',fontsize=6.5,ncol=2,loc='upper left',handlelength=1.2,columnspacing=.8)
ax[1].set_xlim(-.2,.2); ax[1].set_ylim(.1,.55); ax[1].set_xlabel(r'$(d-d_c)(L/12)^{1/\nu}$'); ax[1].set_ylabel('$W$')
L,c,u,idx,wh=pv.frame(g,lmin=6,lmax=72,channels='W')
r=pv.evalpoly(c[:,0],p[0]); s=np.array([pv.evalpoly(cc[1:],p[0]).std(0,ddof=1) for cc in c])
ax[2].errorbar(L,r[:,2],s[:,2],fmt='o',ms=3,color='C0',mfc='w',label="$W'$"); ax[2].errorbar(L,r[:,3],s[:,3],fmt='s',ms=3,color='C3',mfc='w',label="$P'$")
xx=np.array([5,85.]); 
for k,col in ((2,'C0'),(3,'C3')):
    a=np.mean(r[L>=12,k]/L[L>=12]**(1/.62998)); ax[2].plot(xx,a*xx**(1/.62998),color=col,lw=.7)
ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlabel('$L$'); ax[2].set_ylabel(r'slope at $d_c$'); ax[2].legend(fontsize=7)
ax[2].set_xticks([6,12,24,48,72]); ax[2].set_xticklabels(['6','12','24','48','72']); ax[2].minorticks_off()
for a,l in zip(ax,'abc'): a.text(.03,.04 if l!='c' else .92,f'({l})',transform=a.transAxes) if l=='c' else a.text(.9,.05,f'({l})',transform=a.transAxes)
fig.tight_layout(pad=.4); fig.savefig(OUT+'/crossing.pdf'); plt.close(fig)
res['slopes']=[dict(L=int(l),W=float(a[0]),We=float(b[0]),P=float(a[1]),Pe=float(b[1]),dW=float(a[2]),dWe=float(b[2]),dP=float(a[3]),dPe=float(b[3])) for l,a,b in zip(L,r,s)]
# fig: exponent vs Lmin, and histograms
fig,ax=plt.subplots(1,2,figsize=(3.4*2,2.2))
rows=[]
for ch,mk,col,off in (('W','o','C0',-.35),('both','s','C3',.35)):
    xs=[];ys=[];es=[]
    for lm in (6,9,12,15,18,21,24,27,30):
        f=pv.frame(g,lmin=lm,lmax=72,channels=ch); q,t,df,e=pv.solve(f)
        fx=[pv.solve(f,fix=v)[1] for v in (1/.62998,1/.67169,1/.71164)]
        rows.append(dict(ch=ch,lmin=lm,dc=d0+q[0],dce=e[0],y=q[1],ye=e[1],chi2=t,df=df,ising=fx[0],xy=fx[1],o3=fx[2]))
        xs.append(lm+off);ys.append(q[1]);es.append(e[1])
    ax[0].errorbar(xs,ys,es,fmt=mk,ms=3,color=col,mfc='w',label={'W':'$W$ only','both':'$W$ and $P$'}[ch])
for v,n in ((1/.62998,'Ising'),(1/.67169,'XY'),(1/.71164,'O(3)')):
    ax[0].axhline(v,color='k',lw=.6,ls='--'); ax[0].text(30.6,v+(.006 if n!='Ising' else -.024),n,ha='right',fontsize=6.5)
ax[0].set_xlabel(r'$L_{\min}$'); ax[0].set_ylabel(r'$1/\nu$'); ax[0].set_ylim(1.36,1.72); ax[0].legend(fontsize=7,loc='upper left')
res['fits']=rows
import csv
for L,c in ((48,'C0'),(60,'C1'),(72,'C2')):
    for k,ls in ((0,'-'),):
        x=np.concatenate([(lambda z:[z[str(600000000+L*1000+k*100+j)][:,4] for j in range(8)])(np.load(f"{A.HERE}/runs_L{L}.npz"))][0])
        z=(x-x.mean())/x.std(); h,b=np.histogram(z,bins=40,range=(-3.5,5),density=True)
        ax[1].step(.5*(b[1:]+b[:-1]),h,where='mid',color=c,label=f'$L={L}$')
ax[1].set_xlabel(r'$(\bar\rho-\langle\bar\rho\rangle)/\sigma$'); ax[1].set_ylabel('probability density'); ax[1].legend(fontsize=7)
for a,l in zip(ax,'ab'): a.text(.92,.9,f'({l})',transform=a.transAxes)
fig.tight_layout(pad=.4); fig.savefig(OUT+'/exponent.pdf')
json.dump(res,open(OUT+'/scaling_numbers.json','w'),indent=1)
for r in rows: print(r['ch'],r['lmin'],"dc %.5f(%.5f) y %.3f(%.3f) %.1f/%d  %.1f %.1f %.1f"%(r['dc'],r['dce'],r['y'],r['ye'],r['chi2'],r['df'],r['ising'],r['xy'],r['o3']))
