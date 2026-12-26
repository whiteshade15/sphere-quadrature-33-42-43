import numpy as np, sys, time, json
from pgrp import *
from scipy.linalg import cho_factor,cho_solve
class Harm:
    def __init__(s,d):
        s.d=d;s.off=[l*l for l in range(d+2)]
    def Y(s,X,der=False):
        d=s.d;x=X[:,2];y=np.sqrt(np.maximum(X[:,0]**2+X[:,1]**2,1e-24));ph=np.arctan2(X[:,1],X[:,0]);n=len(x)
        out=np.empty(((d+1)**2,n));dt=np.empty_like(out) if der else None;dp=np.zeros_like(out) if der else None
        Am=np.ones(n)
        for m in range(d+1):
            if m:Am=Am*y*np.sqrt((2*m+1)/(2*m))
            A=np.empty((d+1-m,n));A[0]=Am
            if m<d:A[1]=np.sqrt(2*m+3)*x*Am
            for l in range(m+2,d+1):
                A[l-m]=np.sqrt((4*l*l-1)/(l*l-m*m))*(x*A[l-m-1]-np.sqrt(((l-1)**2-m*m)/(4*(l-1)**2-1))*A[l-m-2])
            L=np.arange(m,d+1);c,si=np.cos(m*ph),np.sin(m*ph);r=1 if m==0 else 2**.5
            ic=L*L+L+m;is_=L*L+L-m
            out[ic]=r*A*c
            if m:out[is_]=r*A*si
            if der:
                D=L[:,None]*x*A;D[1:]-=np.sqrt((L[1:]**2-m*m)*(2*L[1:]+1)/(2*L[1:]-1))[:,None]*A[:-1];D/=y
                dt[ic]=r*D*c;dp[ic]=-r*m*A*si
                if m:dt[is_]=r*D*si;dp[is_]=r*m*A*c
        return (out,dt,dp) if der else out
class Prob:
    def __init__(s,name,d,ks,mir,M,rng):
        s.name,s.d,s.M=name,d,M;s.G=groups()[name] ;s.g=len(s.G)
        orb,cl=orbits_special(s.G);s.sp=[o[0] for k,o in zip(ks,orb) if k];s.ssz=[len(o) for k,o in zip(ks,orb) if k]
        s.planes=[c[0] for c in cl];s.mir=mir;assert len(mir)==len(cl)
        s.nor=[s.planes[i] for i,k in enumerate(mir) for _ in range(k)]
        s.m=len(s.nor);s.N=sum(s.ssz)+s.m*s.g//2+M*s.g
        s.frames=[]
        for v in s.nor:
            u,_,vt=np.linalg.svd(np.array(v)[None]);s.frames.append((vt[1],vt[2]))
        s.sz=np.array([s.g/2]*s.m+[s.g]*M+s.ssz)
        s.H=Harm(d);r=np.random.default_rng(5);inv=ninv(s.G,d);K=max(inv)+8
        X=r.normal(size=(K,3));X/=np.linalg.norm(X,axis=1,keepdims=True)
        Y=sum(s.H.Y(X@g.T) for g in s.G)/s.g
        B=np.zeros((sum(inv),(d+1)**2));i=0
        for l in range(d+1):
            u,S,vt=np.linalg.svd(Y[l*l:(l+1)**2],full_matrices=False);k=inv[l]
            assert (k==0 or S[k-1]>1e-3) and (k>=len(S) or S[k]<1e-9),(l,k,S)
            B[i:i+k,l*l:(l+1)**2]=u[:,:k].T;i+=k
        s.B=B;s.e=np.zeros(len(B));s.e[0]=np.sign(B[0,0]);s.nu=2*s.m+3*M+len(s.sp)
        s.Ysp=(B@s.H.Y(np.array(s.sp)))*np.array(s.ssz) if s.sp else np.zeros((len(B),0))
        s.used=np.abs(B).max(0)>1e-12;s.Bu=B[:,s.used]
    # etat: X (m+M,3), w (m+M+sp)
    def start(s,rng):
        n=s.m+s.M;X=rng.normal(size=(n,3));fr=[np.array(f) for f in s.frames]
        def proj(X):
            for i,f in enumerate(fr):X[i]=(X[i]@f.T)@f
            return X/np.linalg.norm(X,axis=1,keepdims=True)
        X=proj(X);S=[s.G@p for p in s.sp];S=[np.unique(np.round(o,9),axis=0) for o in S];S=np.concatenate(S) if S else np.zeros((0,3))
        a=(4*np.pi/s.N)**.5
        for it in range(120):
            Y=np.concatenate([(X@g.T) for g in s.G]+[S]);wt=np.array(([.5]*s.m+[1]*s.M)*s.g+[1]*len(S))
            df=X[:,None]-Y[None];r2=(df**2).sum(-1);r2=np.where(r2<1e-12,np.inf,r2+.01*a*a)
            F=(df*(wt/r2**2.5)[...,None]).sum(1)*a**5*.05*(1-it/160)
            nn=np.linalg.norm(F,axis=1,keepdims=True);F*=np.minimum(1,.2*a/np.maximum(nn,1e-30));X=proj(X+F)
        return X,np.full(n+len(s.sp),1/s.N)
    def fj(s,X,w):
        n=len(X);Y,Dt,Dp=s.H.Y(X,True);u=s.used
        A=s.Bu@Y[u];At=s.Bu@Dt[u];Ap=s.Bu@Dp[u];c=s.sz[:n]*w[:n]
        F=A@c+s.Ysp@w[n:]-s.e
        y=np.sqrt(np.maximum(X[:,0]**2+X[:,1]**2,1e-24))
        et=np.stack([X[:,0]*X[:,2]/y,X[:,1]*X[:,2]/y,-y],1);ep=np.stack([-X[:,1]/y,X[:,0]/y,0*y],1)
        m=s.m;tan=np.array([np.cross(v,x) for v,x in zip(s.nor,X)]).reshape(-1,3)
        gm=At[:,:m]*(et[:m]*tan).sum(1)+Ap[:,:m]*(ep[:m]*tan).sum(1)/y[:m]
        J=np.hstack([gm*c[:m],At[:,m:]*c[m:],Ap[:,m:]*c[m:]/y[m:],A*s.sz[:n],s.Ysp])
        return F,J,(et,ep,tan)
    def step(s,X,w,dx,fr):
        et,ep,tan=fr;m,M=s.m,s.M;X=X.copy()
        X[:m]+=dx[:m,None]*tan;X[m:]+=dx[m:m+M,None]*et[m:]+dx[m+M:m+2*M,None]*ep[m:]
        X/=np.linalg.norm(X,axis=1,keepdims=True);return X,w+dx[m+2*M:]
    def solve(s,X,w,itmax=300,tol=1e-29):
        sc=np.concatenate([np.ones(s.m+2*s.M),np.full(len(w),4/s.N)]);F,J,fr=s.fj(X,w);e=F@F;h=[e];lam=1e-3
        for it in range(itmax):
            Js=J*sc;A=Js.T@Js;g=Js.T@F;dg=np.trace(A)/len(A);ok=False
            for _ in range(10):
                try:dx=-sc*cho_solve(cho_factor(A+lam*dg*np.eye(len(A))),g)
                except Exception:lam=max(10*lam,1e-15);continue
                X2,w2=s.step(X,w,dx,fr);F2,J2,fr2=s.fj(X2,w2)
                if F2@F2<e:ok=True;break
                lam*=4
            if not ok:break
            X,w,F,J,fr=X2,w2,F2,J2,fr2;e=F@F;lam=max(lam/5,1e-15);h.append(e)
            if e<tol:break
            if it>30 and h[-15]/e<1.1:break
        return X,w,e
def run(name,d,ks,mt,M,T,seed):
    rng=np.random.default_rng(seed);G=groups()[name];orb,cl=orbits_special(G);cap=np.array([len(c) for c in cl],float)
    cache={};t0=time.time();k=0;best=9;neg=0
    while time.time()-t0<T:
        if len(cl)>1:
            mir=rng.multinomial(mt,cap/cap.sum()) if k%3==0 else np.array([round(mt*cap[0]/cap.sum())]+[0]*(len(cl)-1))
            if k%3: 
                r=mt-mir[0]
                for i in range(1,len(cl)):q=int(round(r/(len(cl)-i)));mir[i]=q;r-=q
                if k%3==2: i,j=rng.integers(0,len(cl),2);mir[i]+=1;mir[j]-=1
            if min(mir)<0:k+=1;continue
        else:mir=np.array([mt]*len(cl),int)
        key=tuple(mir)
        if key not in cache:cache[key]=Prob(name,d,ks,key,M,rng)
        p=cache[key];k+=1;X,w,e=p.solve(*p.start(rng));best=min(best,e)
        if e<1e-24:
            if w.min()>0:
                print('OK',d,name,'N',p.N,'e %.1e'%e,'minwN %.3f'%(w.min()*p.N),'mir',key,'essai',k,'%ds'%(time.time()-t0),'neg',neg,flush=True)
                pts=[];ws=[]
                for x,wi in zip(list(X)+p.sp,w):
                    o=[]
                    for y in p.G@x:
                        if not any(np.linalg.norm(y-z)<1e-7 for z in o):o.append(y)
                    pts+=o;ws+=[wi]*len(o)
                if len(pts)!=p.N:print('  collision',len(pts));continue
                np.savetxt(f'rule_{d}_{p.N}_{name}.txt',np.c_[pts,ws],fmt='%.17g');np.savez(f'state_{d}_{p.N}_{name}.npz',X=X,w=w,ks=ks,mir=key,M=M);return True
            neg+=1
    print('--',d,name,'N',p.N,'ks',ks,'m',mt,'M',M,'essais',k,'best %.1e'%best,'neg',neg,flush=True);return False
if __name__=='__main__':
    for job in sys.argv[2:]:
        n,d,ks,m,M=job.split(':');run(n,int(d),[int(c) for c in ks],int(m),int(M),float(sys.argv[1]),1)
