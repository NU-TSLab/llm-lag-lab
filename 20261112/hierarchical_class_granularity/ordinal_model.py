"""Weighted proportional-odds logistic likelihood with ordered cutpoints.

No external model/package is installed. The loss is summed weighted NLL plus
||beta||^2/(2*C). Cutpoints are unpenalized; increments are softplus constrained.
"""
import numpy as np
from scipy.special import expit,log_expit
from scipy.optimize import minimize


def decode(z,p,k):
    beta=z[:p];raw=z[p:]
    theta=np.empty(k-1);theta[0]=raw[0]
    if k>2:theta[1:]=theta[0]+np.cumsum(np.logaddexp(0,raw[1:])+1e-6)
    return beta,theta


def objective(z,X,y,w,C,k):
    n,p=X.shape;beta,theta=decode(z,p,k);eta=X@beta
    logp=np.empty(n);g_eta=np.zeros(n);g_theta=np.zeros(k-1)
    first=y==0;last=y==k-1;middle=~(first|last)
    u=theta[0]-eta[first];logp[first]=log_expit(u)
    val=w[first]*expit(-u);g_eta[first]=val;g_theta[0]-=val.sum()
    l=theta[-1]-eta[last];logp[last]=log_expit(-l)
    val=w[last]*expit(l);g_eta[last]=-val;g_theta[-1]+=val.sum()
    if middle.any():
        yy=y[middle];u=theta[yy]-eta[middle];l=theta[yy-1]-eta[middle]
        gap=theta[yy]-theta[yy-1]
        logp[middle]=log_expit(u)+log_expit(-l)+np.log(-np.expm1(-gap))
        ratio=np.exp(-gap)/(-np.expm1(-gap))
        upper=w[middle]*(expit(-u)+ratio)
        lower=w[middle]*(expit(l)+ratio)
        np.add.at(g_theta,yy,-upper);np.add.at(g_theta,yy-1,lower)
        g_eta[middle]=w[middle]*(expit(-u)-expit(l))
    grad_beta=X.T@g_eta+beta/C
    grad_raw=np.empty(k-1);grad_raw[0]=g_theta.sum()
    if k>2:grad_raw[1:]=np.cumsum(g_theta[::-1])[::-1][1:]*expit(z[p+1:])
    loss=-float(w@logp)+float(beta@beta)/(2*C)
    return loss,np.r_[grad_beta,grad_raw]


class ProportionalOdds:
    def __init__(self,C=.1,k=3):self.C=C;self.k=k
    def fit(self,X,y,sample_weight):
        X=np.asarray(X,float);y=np.asarray(y,int);w=np.asarray(sample_weight,float);p=X.shape[1]
        counts=np.bincount(y,weights=w,minlength=self.k)
        if (counts==0).any():raise ValueError('An ordinal training class is absent; not silently removed')
        cum=np.clip(np.cumsum(counts)[:-1]/counts.sum(),1e-7,1-1e-7)
        theta=np.log(cum/(1-cum));raw=np.empty(self.k-1);raw[0]=theta[0]
        if self.k>2:
            gap=np.maximum(np.diff(theta)-1e-6,1e-6)
            raw[1:]=gap+np.log(-np.expm1(-gap))
        z=np.r_[np.zeros(p),raw]
        result=minimize(objective,z,args=(X,y,w,self.C,self.k),jac=True,method='L-BFGS-B',
            options={'maxiter':3000,'ftol':1e-11,'gtol':1e-6,'maxls':40})
        self.retried=False
        if not result.success:
            self.retried=True
            result=minimize(objective,result.x,args=(X,y,w,self.C,self.k),jac=True,method='L-BFGS-B',
                options={'maxiter':10000,'ftol':1e-12,'gtol':1e-7,'maxls':60})
        self.coef_,self.thresholds_=decode(result.x,p,self.k)
        self.success_=bool(result.success);self.n_iter_=int(result.nit)
        self.gradient_norm_=float(np.max(abs(result.jac)));self.loss_=float(result.fun)
        self.message_=str(result.message);self.parameters_=result.x
        return self
    def predict_proba(self,X):
        cumulative=expit(self.thresholds_[None,:]-np.asarray(X)@self.coef_[:,None])
        result=np.diff(np.c_[np.zeros(len(X)),cumulative,np.ones(len(X))],axis=1)
        assert result.min()>-1e-12 and np.allclose(result.sum(1),1)
        return np.maximum(result,0)
