import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, core, config as C
from scipy import stats, optimize
lv=np.array([.1,.25,.5,.75,.9])
def fit(q):
    tq=q(lv); iqr=q(.75)-q(.25)
    def res(p):
        mu,ls,e,ld=p; return (core.sas_quantile(lv,mu,np.exp(ls),e,np.exp(ld))-tq)/iqr
    r=optimize.least_squares(res,[q(.5),np.log(iqr/1.349),0,0],xtol=1e-14,ftol=1e-14)
    mu,ls,e,ld=r.x; return (lambda p: core.sas_quantile(p,mu,np.exp(ls),e,np.exp(ld))), np.abs(r.fun).max(), iqr
extra={'Gamma(2)':stats.gamma(2).ppf,'Weibull(1.5)':stats.weibull_min(1.5).ppf,'Lognormal(1)':stats.lognorm(1).ppf,'t3':stats.t(3).ppf,'InvGauss(1)':stats.invgauss(1).ppf}
print("SAS fitted to quantiles at 0.10..0.90 only (the visited region); extrapolation gap in IQR units")
print(f"{'curve':16s} fitmax  gap.95  gap.99  gap.05  gap.01")
for n,q in [(a,b) for a,b,_ in C.CATALOG]+list(extra.items()):
    f,fm,iqr=fit(q)
    g=lambda p:(f(p)-q(p))/iqr
    print(f"{n:16s} {fm:.3f}  {g(.95):+.3f}  {g(.99):+.3f}  {g(.05):+.3f}  {g(.01):+.3f}")
