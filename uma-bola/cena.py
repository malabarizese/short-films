import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.interpolate import PchipInterpolator
G=9.81; FPS=30; NF=441; DUR=14.7; R=.04
rng=np.random.default_rng(7)
# ---- posições finais: girassol ----
N=256; C=.112; i=np.arange(N); ang=i*2.399963; rad=C*np.sqrt(i); 
P=np.stack([rad*np.cos(ang),rad*np.sin(ang)],1)
# ---- batidas da multiplicação ----
# laço: a queda do ápice É a primeira batida. t e t+PER são o mesmo instante
H0=.35; I=[1.35,2.17,2.91,3.57,4.17,4.73,5.26,5.77,6.27]; S0=6.79; W=6.86; S1=S0+W; TM=.70; AP=S1+TM; Q0=AP+TM; PER=Q0-H0
pai=np.zeros(N,int); nasce=np.zeros(N)
for k in range(8):
    a=np.arange(2**k); b=np.arange(2**k,2**(k+1)); D=((P[a][:,None]-P[b][None])**2).sum(-1); r,c=linear_sum_assignment(D); pai[b[c]]=a[r]; nasce[b]=I[k+1]
# trechos por bola: (t0,t1,x0,z0,x1,z1,v0) altura = r + v0 t - g t²/2
seg=[[] for _ in range(N)]
hv=lambda T:G*T/2
for b in range(N):
    p0=P[pai[b]] if b else P[0]
    for k in range(1,9):
        t0=I[k]; t1=I[k+1] if k<8 else S0
        if b>=2**k: continue
        ini=P[pai[b]] if (b>=2**(k-1) and b>0) else P[b]
        seg[b].append((t0,t1,*ini,*P[b],hv(t1-t0)))
# ondas: cada anel dá um número inteiro de batidas em W, então todos se reencontram em S1
anel=np.minimum((rad/(rad.max()+1e-6)*12).astype(int),11); nb=9+anel
for b in range(N):
    T=W/nb[b]
    for k in range(nb[b]): seg[b].append((S0+k*T,S0+(k+1)*T,*P[b],*P[b],hv(T)))
# reunião: todas sobem juntas e convergem no ápice
for b in range(N): seg[b].append((S1,AP,*P[b],0,0,G*TM))
# a que sobrou
seg[0][-1]=(S1,Q0,*P[0],0,0,G*TM)
seg[0].insert(0,(H0,I[0],0,0,0,0,hv(I[0]-H0))); seg[0].insert(1,(I[0],I[1],0,0,0,0,hv(I[1]-I[0])))
seg=[np.array([[q if q is not None else np.nan for q in s] for s in L]) for L in seg]
# ---- eventos de batida (tempo, bola, velocidade, x, z) ----
BAT=[(s[0],b,s[6],s[2],s[3]) for b in range(N) for s in seg[b]]; BAT=sorted((t,b,G*TM if t==H0 else v,x,z) for t,b,v,x,z in BAT)
cor0=np.array([.018,.355,.088]); cre=np.array([.80,.72,.60])
COR=np.array([cre*(1+.10*(rng.random()-.5))*np.array([1,1-.05*rng.random(),1-.14*rng.random()]) for _ in range(N)]); COR[0]=cor0
eixo=rng.normal(size=(N,64,3)); eixo/=np.linalg.norm(eixo,axis=-1,keepdims=True); giro=rng.uniform(1.0,4.2,(N,64)); 
def rot(a,t):
    K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
base=[None]*N
for b in range(N):
    M=rot(eixo[b,63],giro[b,63]*3); L=[]
    for k,s in enumerate(seg[b]):
        L.append(M); M=rot(eixo[b,k%60],giro[b,k%60]*(s[1]-s[0])*(1 if s[0]<Q0-.01 else .8))@M
    base[b]=(L,M)
from scipy.spatial.transform import Rotation as Ro
_d=Ro.from_matrix(base[0][0][0]@base[0][0][-1].T).as_rotvec(); _u=len(seg[0])-1
def orienta(b,k,u):
    if b==0 and k==_u: return Ro.from_rotvec(_d*u/(Q0-S1)).as_matrix()@base[0][0][k]
    return rot(eixo[b,k%60],giro[b,k%60]*u)@base[b][0][k]
def estado(b,t):
    """centro, achatamento, raio, (orientação) da bola b no tempo t; None se ainda não existe"""
    s=seg[b]
    if b==0: t=t+PER if t<H0 else t
    if b and (t<nasce[b] or t>=AP): return None
    k=np.searchsorted(s[:,0],t,side='right')-1; r=R
    if k<0:
        k=0
    q=s[k]; u=t-q[0]; T=q[1]-q[0]; f=np.clip(u/T,0,1) if T>0 else 0
    if np.isnan(q[6]): y=R+G*(1.0**2-u**2)/2 if u>0 else R+G/2; 
    else: y=R+q[6]*u-G*u*u/2
    if b==0 and t>=S1 and t<Q0: f=min(1,(t-S1)/TM)
    x,z=q[2]+(q[4]-q[2])*f,q[3]+(q[5]-q[3])*f
    if S1<=t<AP: # encolhem para caber umas entre as outras
        k_=1-(t-S1)/TM; r=R if b==0 else min(R,max(.004,C*.62*k_+.0045))
    if b and t-nasce[b]<.05: r=R*(.80+.20*(t-nasce[b])/.05)
    # achatamento no contato
    imp=min(abs(u) if k>0 or b==0 else 9,abs(q[1]-t)); vel=min(1.,(q[6] if not np.isnan(q[6]) else G)/7); a=1-.20*vel*np.exp(-(imp/.013)**2)
    y=max(R*a,y) if imp>.02 else max(r*a,y-(r-r*a)*np.exp(-(imp/.013)**2)); 
    return (x,y,z),a,r,(k,u)
def quadro_bolas(t,ob=.5/FPS):
    c=[];rr=[];sy=[];al=[];ro=[]
    for b in range(N):
        e=[estado(b,t+d) for d in (0,ob/2,ob)]
        if e[1] is None: continue
        if e[0] is None: e[0]=e[1]
        if e[2] is None: e[2]=e[1]
        c.append([q[0] for q in e]);sy.append([q[1] for q in e]);rr.append(e[1][2]);al.append(COR[b])
        M=orienta(b,*e[1][3])
        ro.append(M)
    f=lambda a:np.ascontiguousarray(np.array(a,np.float32)); return len(c),f(c),f(rr),f(sy),f(al),f(ro)
# ---- câmera: t, pos, olhar, fov vertical, foco extra(None=olhar), raio da lente ----
K=[(0.35,(.50,.12,1.00),(0,.20,0),46,.0068),
   (1.35,(.49,.095,.90),(.0,.17,0),46,.0060),
   (2.2,(.52,.12,.97),(.0,.17,0),46,.0062),
   (3.15,(.66,.24,1.22),(.0,.16,0),47,.0072),
   (4.25,(.90,.64,1.86),(0,.12,0),48,.0100),
   (5.45,(.98,1.45,2.82),(0,.10,-.02),51,.012),
   (6.85,(.85,2.85,3.45),(0,.10,0),54,.013),
   (8.55,(.40,4.35,3.05),(0,.0,.05),58,.013),
   (10.05,(.10,5.35,1.50),(0,.0,.10),62,.012),
   (11.35,(.30,4.25,3.05),(0,.0,.05),58,.013),
   (12.65,(.95,1.45,3.55),(0,.22,0),53,.015),
   (13.5,(1.50,.66,3.25),(0,.36,0),52,.015),
   (13.9,(1.55,.42,3.00),(0,1.20,0),60,.012),
   (14.27,(.85,.46,1.85),(0,1.95,0),54,.010),
   (14.62,(.56,.34,1.28),(0,1.62,0),50,.0090)]
K=[(k[0]+j*PER,*k[1:]) for j in (-1,0,1) for k in K]
tk=np.array([k[0] for k in K]); val=np.array([[*k[1],*k[2],k[3],k[4]*1000] for k in K])
g=np.arange(-6,PER+6,1/240); cru=PchipInterpolator(tk,val,extrapolate=False)(g)
from scipy.ndimage import gaussian_filter1d as gf
suave=gf(cru,240*.16,axis=0,mode='nearest')
rz=np.random.default_rng(3); _m=np.arange(4,40); tr=np.stack([sum(rz.normal()*np.exp(-m/14)*np.sin(2*np.pi*m*g/PER+rz.uniform(0,6.28)) for m in _m) for _ in range(5)],1); tr/=tr.std(0)
_gy=np.array([estado(0,x%PER)[0][1] if H0<x%PER<5.15 else R for x in g]); _gy=np.maximum(gf(_gy,240*.09,mode='nearest'),.0)
def cam(t):
    q=np.array([np.interp(t,g,suave[:,j]) for j in range(8)]); w=np.interp(t%PER,[0,3.4,4.75,PER],[.62,.5,0,0]) if t%PER>H0 else .62; yb=np.interp(t-.055,g,_gy); q[4]+=w*(yb-R); q[1]+=w*.10*(yb-R); d0=np.linalg.norm(q[3:6]-q[:3]); n=np.array([np.interp(t,g,tr[:,j]) for j in range(5)])
    p=q[:3]+n[:3]*.0011*d0**.7; h=q[3:6]+np.array([n[3],n[4],0])*.0016*d0
    # tranco leve nas batidas grandes
    for ti,a in ((S1,.010),(H0,.005),(Q0,.005)):
        if t>ti: h=h+np.array([0,a*d0*np.exp(-(t-ti)*9)*np.sin((t-ti)*46),0])
    f=h-p; fo=np.linalg.norm(f); f/=fo; r=np.cross(f,[0,1,0]); r/=np.linalg.norm(r); u=np.cross(r,f)
    # foco: na bola verde nos planos próximos e no voo; no centro do conjunto no resto
    e=estado(0,t%PER) if t%PER<I[1]+1.2 or t%PER>S1 else None
    if e is not None: fo=max(.12,np.dot(np.array(e[0])-p,f))
    return np.array([*p,*f,*r,*u,np.tan(np.radians(q[6]/2)),fo,q[7]/1000],np.float32)
def foco_suave():
    ts=np.arange(-2,PER+2,1/120); z=np.array([cam(t)[13] for t in ts]); return ts,np.exp(gf(np.log(z),120*.10,mode='nearest'))
_ts,_z=foco_suave()
def camera(t,ob=.5/FPS):
    a,b=cam(t),cam(t+ob); a[13]=np.interp(t,_ts,_z); b[13]=np.interp(t+ob,_ts,_z); return np.concatenate([a,b]).astype(np.float32)
# ---- poeira ----
nA=9000; r1=np.random.default_rng(5); A0=np.stack([r1.uniform(-3.2,3.2,nA),r1.uniform(0,2.8,nA),r1.uniform(-4.5,4.5,nA)],1); nB=2600; A1=np.stack([r1.uniform(-.7,.7,nB),r1.uniform(0,.6,nB),r1.uniform(-.8,.8,nB)],1); A0=np.concatenate([A0,A1]); 
Af=r1.uniform(0,6.28,(len(A0),6)); Aw=r1.uniform(.15,.7,(len(A0),3)); Av=r1.normal(0,.010,(len(A0),3))+[.008,-.004,.004]; At=np.where(np.arange(len(A0))<nA,r1.lognormal(-8.9,.35,len(A0)),r1.lognormal(-9.6,.35,len(A0))); 
Am=r1.integers(1,4,(len(A0),3)); An=r1.integers(4,10,(len(A0),3))
def ar(t): f=2*np.pi*t/PER; return A0+.055*np.sin(Am*f+Af[:,:3])+.007*np.sin(An*f+Af[:,3:])
puff=[]  # nuvem de pó em cada batida forte
def novo(t0,x,z,n,vm,seed):
    q=np.random.default_rng(seed); a=q.uniform(0,6.283,n); v=vm*q.gamma(2.2,.33,n); el=q.uniform(.03,.6,n)**1.3
    puff.append(dict(t=t0,p=np.stack([x+.030*np.cos(a),np.full(n,.002),z+.030*np.sin(a)],1),v=np.stack([v*np.cos(a)*np.cos(el),v*np.sin(el)+.05,v*np.sin(a)*np.cos(el)],1),k=q.uniform(5,11,n),s=q.lognormal(-9.35,.45,n),f=q.uniform(0,6.28,(n,3)),w=q.uniform(.8,2.4,(n,3)),vi=q.uniform(1.2,4.5,n)))
novo(H0,0,0,3000,1.0,3); novo(I[0],0,0,2000,.85,1); novo(I[1],0,0,1500,.7,2)
for m,(tt,b,vv,x_,z_) in enumerate(BAT):
    if I[1]<tt<S0-.01: novo(tt,x_,z_,int(700/(1+.10*2**I.index(min(I,key=lambda q:abs(q-tt))))) if True else 0,.5,100+m)
    if abs(tt-S1)<.001: novo(tt,x_,z_,130,.85,9000+m)
def poeira(t,dt):
    P0=[ar(t)];P1=[ar(t+dt)];S=[At];Br=[np.full(len(A0),5.)]
    for q in puff:
        u=(t-q['t'])%PER
        if u>5: continue
        for w,L in ((u,P0),(u+dt,P1)):
            d=(1-np.exp(-q['k']*w))/q['k']; p=q['p']+q['v']*d[:,None]; p=p+np.minimum(1,w*1.5)*.010*np.sin(q['w']*w+q['f']); p[:,1]=np.abs(p[:,1]-.010*w*w*.5)+.0006; L.append(p)
        S.append(q['s']);Br.append(np.exp(-u/q['vi'])*15.*(1-.5*np.exp(-u/.07))*min(1,(5-u)/1.5))
    return np.concatenate(P0),np.concatenate(P1),np.concatenate(S),np.concatenate(Br)
