import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, core, config as C
from scipy import stats
rng=np.random.default_rng(1)
cat=[(n,core.ratios_from_qfun(q)) for n,q,_ in C.CATALOG]
z=rng.standard_normal((2,400_000))
print("E1: width multiplier k on R (probit center)")
print(" k   extreme%  #outside90  worst(curve,pct)")
for k in [1,1.25,1.5,1.75,2,2.5]:
    T=2+np.exp(C.R_A+k*C.R_B*z[0]); u=k*C.R_C*z[1]
    r=core.ratios(core.delta_from_T(T),u); R95,R05=r['R95'],r['R05']
    ext=np.mean((R95>3)|(R05>3))*100
    out=[];worst=(None,0.5)
    for n,c in cat[1:]:
        p=[np.mean(R95<c['R95']),np.mean(R05<c['R05'])]
        pe=max(p,key=lambda x:abs(x-.5))
        if abs(pe-.5)>abs(worst[1]-.5): worst=(n,pe)
        if pe<.05 or pe>.95: out.append(n)
    print(f"{k:4.2f} {ext:7.2f}  {len(out)} {out}  {worst[0]} {worst[1]:.3f}")
print(list(cat[0][1].keys()))
