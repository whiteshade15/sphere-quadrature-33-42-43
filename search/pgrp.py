import numpy as np, itertools
from math import pi,sin,cos,sqrt
def R(ax,a):
    ax=np.array(ax,float);ax/=np.linalg.norm(ax);K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]])
    return np.eye(3)+sin(a)*K+(1-cos(a))*K@K
def close(gens):
    G=[np.eye(3)]
    seen={tuple(np.round(G[0],6).ravel()+0.)}
    q=list(G)
    while q:
        x=q.pop()
        for g in gens:
            y=x@g;k=tuple(np.round(y,6).ravel()+0.)
            if k not in seen: seen.add(k);G.append(y);q.append(y)
    return np.array(G)
I3=-np.eye(3);sh=np.diag([1,1,-1.]);sv=np.diag([1,-1,1.]);ph=(1+sqrt(5))/2
def groups(nmax=12):
    out={}
    for n in range(1,nmax+1):
        c=R([0,0,1],2*pi/n);d2=R([1,0,0],pi)
        out[f'C{n}']=[c];out[f'S{2*n}']=[R([0,0,1],pi/n)@sh]
        out[f'C{n}v']=[c,sv];out[f'C{n}h']=[c,sh]
        if n>1:
            out[f'D{n}']=[c,d2];out[f'D{n}h']=[c,d2,sh];out[f'D{n}d']=[R([0,0,1],pi/n)@sh,sv]
    t=[R([1,1,1],2*pi/3),R([0,0,1],pi)];o=[R([1,1,1],2*pi/3),R([0,0,1],pi/2)];i=[R([0,1,ph],2*pi/5),R([1,1,1],2*pi/3)]
    out.update(T=t,Th=t+[I3],Td=t+[-R([0,0,1],pi/2)],O=o,Oh=o+[I3],I=i,Ih=i+[I3])
    return {k:close(v) for k,v in out.items()}
def ninv(G,d):
    tr=np.trace(G,axis1=1,axis2=2);dt=np.linalg.det(G).round()
    a=np.arccos(np.clip((tr*dt-1)/2,-1,1));s=0
    r=[]
    for l in range(d+1):
        c=np.where(a<1e-4,2*l+1,np.sin((l+.5)*a)/np.where(a<1e-4,1,np.sin(a/2)))*dt**l
        r.append(int(round(c.mean())))
    return r
def orbits_special(G):
    dt=np.linalg.det(G).round();tr=np.trace(G,axis1=1,axis2=2);pts=[]
    for g,s,t in zip(G,dt,tr):
        if s>0 and t<3-1e-6:
            u,S,vt=np.linalg.svd(g-np.eye(3));pts+=[vt[2],-vt[2]]
    orb=[]
    for p in pts:
        if any(np.min(np.linalg.norm(o-p,axis=1))<1e-5 for o in orb):continue
        o=np.unique(np.round(G@p,8)+0.,axis=0);
        k=[]
        for y in G@p:
            if not any(np.linalg.norm(y-z)<1e-5 for z in k):k.append(y)
        orb.append(np.array(k))
    # miroirs: classes de plans
    nm=[]
    for g,s,t in zip(G,dt,tr):
        if s<0 and abs(t-1)<1e-6:
            u,S,vt=np.linalg.svd(g+np.eye(3));nm.append(vt[2])
    cl=[]
    for v in nm:
        if any(min(np.linalg.norm(w-v),np.linalg.norm(w+v))<1e-5 for c in cl for w in c):continue
        c=[]
        for y in G@v:
            if not any(min(np.linalg.norm(y-z),np.linalg.norm(y+z))<1e-5 for z in c):c.append(y)
        cl.append(c)
    # distinguer aussi continus: Cs (C1h) etc. ok
    return orb,cl
def gauge(G,name):
    if name in('C1','S2'):return 3
    if name[0] in 'S' or (name[0]=='C' and (name[1:].isdigit() or name.endswith('h'))):return 1
    if name=='C1v':return 1
    return 0
