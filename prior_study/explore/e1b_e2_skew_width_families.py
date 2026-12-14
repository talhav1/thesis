import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, core, config as C
rng=np.random.default_rng(2)
cat=[(n,core.ratios_from_qfun(q)) for n,q,_ in C.CATALOG]
z=rng.standard_normal((2,400_000))
print("E1b: widen S only (T at R width)")
for kS in [1,1.5,2,2.5,3]:
    T=2+np.exp(C.R_A+C.R_B*z[0]); u=kS*C.R_C*z[1]
    r=core.ratios(core.delta_from_T(T),u)
    ext=np.mean((r['R95']>3)|(r['R05']>3))*100
    out=[n for n,c in cat[1:] if min(np.mean(r['R95']<c['R95']),np.mean(r['R05']<c['R05']))<.05 or max(np.mean(r['R95']<c['R95']),np.mean(r['R05']<c['R05']))>.95]
    P=np.mean(np.abs(np.tanh(u))<0.5)
    print(f"kS={kS:3.1f} extreme={ext:5.2f}%  P(|S|<.5)={P:.2f} outside={out}")
# E2: many families in (T,S)
from scipy import stats
fams={'gamma':[(stats.gamma(a).ppf) for a in [1,2,4,9,25]],
 'weibull':[stats.weibull_min(c).ppf for c in [1,1.5,2,3.6,6,10]],
 'gumbel_max':[stats.gumbel_r.ppf],'gumbel_min(cloglog)':[stats.gumbel_l.ppf],
 'skewnorm':[stats.skewnorm(a).ppf for a in [1,2,4,10]],
 'lognorm':[stats.lognorm(s).ppf for s in [.1,.25,.5,.75,1]],
 'invgauss':[stats.invgauss(m).ppf for m in [.2,.5,1,2]],
 'loglogistic':[stats.fisk(c).ppf for c in [2,4,8]],
 'GEV':[stats.genextreme(c).ppf for c in [-.3,-.1,.1,.3]],
}
labels={'gamma':[1,2,4,9,25],'weibull':[1,1.5,2,3.6,6,10],'gumbel_max':['-'],'gumbel_min(cloglog)':['-'],'skewnorm':[1,2,4,10],'lognorm':[.1,.25,.5,.75,1],'invgauss':[.2,.5,1,2],'loglogistic':[2,4,8],'GEV':[-.3,-.1,.1,.3]}
print("\nE2: family  param  T   S   R95  R05  (T0=2.412)")
for f,qs in fams.items():
    for lab,q in zip(labels[f],qs):
        r=core.ratios_from_qfun(q)
        print(f"{f:20s} {str(lab):5s} T={r['T']:.3f} S={r['S']:+.3f} R95={r['R95']:.2f} R05={r['R05']:.2f}")
