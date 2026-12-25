import numpy as np,scipy.signal as ss,wave
import cena as c
SR=48000; n=round(SR*c.PER); seco=np.zeros((2,n+SR*6)); env=np.zeros((2,n+SR*6)); rg=np.random.default_rng(1)
def passa(x,f,t='low',o=2): return ss.sosfilt(ss.butter(o,f,t,fs=SR,output='sos'),x)
# batida de borracha na madeira: corpo do piso + estalo + modos da tábua
def toque(v,tam=1.,seed=0):
    q=np.random.default_rng(seed); m=int(SR*.6); t=np.arange(m)/SR; f0=q.uniform(82,100)*tam
    x=np.sin(2*np.pi*(f0*t+ 26*(1-np.exp(-t*45))/45*1.4))*np.exp(-t*15)*1.0
    for f,a,d in ((188,.42,24),(311,.26,34),(467,.17,44),(742,.09,60),(1130,.05,85)): x+=a*np.sin(2*np.pi*f*q.uniform(.95,1.05)*tam**.5*t+q.uniform(0,6))*np.exp(-t*d)
    r=passa(q.normal(size=m),[250,2600+2600*v],'band')*np.exp(-t*190)*.8*(.4+v); return (x+r)*np.minimum(1,t/.0006)
# nota de madeira/vidro por anel: pentatônica de ré
esc=[0,2,4,7,9]; hz=lambda k:146.83*2**((12*(k//5)+esc[k%5])/12)
def nota(k,v,seed):
    q=np.random.default_rng(seed); m=int(SR*1.7); t=np.arange(m)/SR; f=hz(k)*q.uniform(.9985,1.0015); d=4.6+f/300
    x=np.sin(2*np.pi*f*t)*np.exp(-t*d)+.28*v*np.sin(2*np.pi*f*3.93*t)*np.exp(-t*d*3.6)+.09*v*np.sin(2*np.pi*f*9.4*t)*np.exp(-t*d*8)+.22*np.sin(2*np.pi*f*2*t)*np.exp(-t*d*1.7)
    return x*np.minimum(1,t/.0015)
def poe(b,x,t,g,pan):
    i=int(t*SR); 
    if i<0 or i>=n: return
    a=(pan+1)*np.pi/4; j=min(len(x),b.shape[1]-i); b[0,i:i+j]+=x[:j]*g*np.cos(a); b[1,i:i+j]+=x[:j]*g*np.sin(a)
TQ=[toque(v,s,k) for k,(v,s) in enumerate([(v,s) for v in (.2,.5,.9) for s in (.9,1.,1.12,1.25)])]
from collections import defaultdict
gr=defaultdict(list)
for (t,b,v,x,z) in c.BAT: gr[round(t,3)].append((b,v,x,z))
for t,L in sorted(gr.items()):
    N=len(L)
    for (b,v,x,z) in L:
        jit=0 if N<3 else rg.uniform(-.004,.006); f=min(1,v/7); pan=np.clip(x/2.2,-.75,.75); k=(0 if f<.35 else 1 if f<.7 else 2)*4+(b%4)
        g=.60*(.04+.96*f**1.25)/max(1,N)**.60; g*=(.30 if c.S0-.01<t<c.S1-.01 else 1.); solo=t<c.I[2]-.1
        poe(seco,TQ[k],t+jit,g*(1.25 if solo else .62),pan)
        if c.I[1]-.01<t<c.S0-.01 and b<48:
            poe(env,nota(5+(b*3)%11 if b else 5,f,b),t+jit,.16/max(1,min(N,48))**.62,pan)
    if N==1 and L[0][0]==0 and t<c.I[1]+.01: poe(env,nota(5,.4,1),t,.10*min(1,L[0][1]/7),0)
# ondas: uma voz por anel; o desenho rítmico é o próprio desenho das alturas
for a in range(12):
    T=c.W/(9+a); m=int((c.anel==a).sum())
    for k in range(9+a):
        t=c.S0+k*T; q=(t-c.S0)/c.W; poe(env,nota(3+a,.55+.3*q,a*31+k),t,(.050+.070*q**1.3)*(1.15 if k%2==0 else .8),(-1)**a*.09*a)
# reencontro: tudo no mesmo instante
for k in (0,2,5,7,9,10,12,15): poe(env,nota(k,.9,900+k),c.S1,.17,(k-7)/14)
m=int(SR*2.2); t=np.arange(m)/SR; poe(seco,np.sin(2*np.pi*(46*t+34*(1-np.exp(-t*22))/22))*np.exp(-t*3.4)*np.minimum(1,t/.002),c.S1,.62,0); poe(seco,passa(rg.normal(size=m),[120,1800],'band')*np.exp(-t*16),c.S1,.30,0)
# sopro que sobe para o ápice e corta em silêncio
t=np.arange(int(SR*c.TM))/SR; u=t/c.TM; x=passa(rg.normal(size=len(t)),[500,5200],'band')*u**2.2*np.minimum(1,(1-u)/.05); poe(env,x,c.S1,.085,0)
# ar da sala e cama grave
N_=n+SR*6; tt=np.arange(N_)/SR
sala=np.stack([passa(rg.normal(size=N_),[70,520],'band')+.10*passa(rg.normal(size=N_),[1500,6000],'band') for _ in range(2)])*.010
g=np.interp(tt,[0,2.1,4.0,6.7,13.1,13.6,14.3,21],[0,0,.25,.6,1,.8,0,0]); cama=np.zeros((2,N_))
for f,a,p in ((73.42,.5,0),(110,.32,.3),(146.83,.22,-.3),(220.3,.11,.5),(293.2,.07,-.5)):
    for d in (-.12,.13): w=np.sin(2*np.pi*(f+d)*tt+rg.uniform(0,6))*(1+.25*np.sin(2*np.pi*.11*tt+rg.uniform(0,6))); cama[0]+=a*w*(1-p*.5); cama[1]+=a*w*(1+p*.5)
cama*=g*.030; dk=np.where(tt<c.S1,1,1)
# reverberação do salão (ruído com queda por faixa e primeiras reflexões)
L_=int(SR*2.6); th=np.arange(L_)/SR; ir=np.zeros((2,L_))
for ch in range(2):
    w=rg.normal(size=L_)
    for lo,hi,rt in ((90,350,1.9),(350,1400,1.7),(1400,4500,1.15),(4500,11000,.65)): ir[ch]+=passa(w,[lo,hi],'band')*10**(-3*th/rt)
    ir[ch]*=np.minimum(1,th/.012); 
    for d,a in ((.011+.002*ch,2.2),(.019-.003*ch,1.8),(.029+.003*ch,1.3)): ir[ch,int(d*SR)]+=a*3
ir/=np.sqrt((ir**2).sum(1,keepdims=True)); soma=seco+env
rv=np.stack([ss.fftconvolve(passa(seco[ch]*.55+env[ch]*1.0,110,'high'),ir[ch])[:N_] for ch in range(2)])
# no ápice, quase silêncio: a cauda abaixa
ca=np.interp(tt,[0,c.S1+.35,c.AP-.03,c.AP+.20,21],[1,1,.55,.16,.10])
cr=np.interp(tt,[0,2.0,2.9,6.5,6.85,9.5,13.4,13.6,21],[1,1,1.25,1.75,1.0,1.0,1.2,1,1]); mix=(soma+rv*.36)*cr; mix=mix*ca+cama; X=mix[:,:n].copy(); k=mix.shape[1]-n; X[:,:k]+=mix[:,n:]  # a cauda do fim cai no comeco
q=SR//2; sl=sala[:,:n].copy(); w=np.linspace(0,1,q); sl[:,:q]=sl[:,:q]*np.sqrt(w)+sala[:,n:n+q]*np.sqrt(1-w); mix=X+sl
mix=np.stack([passa(np.tile(q,2),28,'high')[n:] for q in mix]); p=np.abs(mix).max(); mix=np.tanh(mix/p*3.1)/np.tanh(3.1)*.82
w=wave.open('som.wav','wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix.T*32767).astype('<i2').tobytes()); w.close()
