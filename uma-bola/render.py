import ctypes,numpy as np,cv2,sys,time,os,pyoidn
import cena as c
lib=ctypes.CDLL('./rt.so'); F=lambda a:a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
def f32(a): return np.ascontiguousarray(a,np.float32)
def prepara(nf=8192,nl=8192): lib.prepara(nf,nl)
_f={}
def limpa(rgb,alb,nor):
    h,w=rgb.shape[:2]
    if (w,h) not in _f:
        d=pyoidn.Device(); d.commit(); o=np.zeros_like(rgb); _f[(w,h)]=(d,)
    d,=_f[(w,h)]; out=np.zeros_like(rgb); f=pyoidn.Filter(d,'RT'); 
    for n,a in (('color',rgb),('albedo',alb),('normal',nor)): f.set_image(n,a,pyoidn.OIDN_FORMAT_FLOAT3,w,h)
    f.set_image('output',out,pyoidn.OIDN_FORMAT_FLOAT3,w,h); f.set_bool('hdr',True); f.commit(); f.execute(); return out
def expo(t): # olho da câmera: EV
    return np.interp(t,[0,1,4.5,7.5,10.5,13,14.4,14.7],[.0,-.05,-.15,-.25,-.35,-.2,.0,.0])
def agx(x):
    M=np.array([[.842479062,.0784336,.0792237451],[.0423282422,.878468636,.0791661274],[.0423756549,.0784336,.879142973]],np.float32); Mi=np.linalg.inv(M).astype(np.float32)
    x=np.maximum(x@M.T,1e-10); x=np.clip((np.log2(x)+12.47393)/16.5,0,1); a=x*x; b=a*a; x=15.5*b*a-40.14*b*x+31.96*b-6.868*a*x+.4298*a+.1191*x-.00232
    l=(x@np.array([.2126,.7152,.0722],np.float32))[...,None]; x=np.clip((x-.5)*1.24+.49,0,None); x=l+(x-l)*1.13; x=np.clip(x@Mi.T,0,1); return x
def acaba(img,t,n):
    h,w=img.shape[:2]; img=img*2**expo(t); s=min(w,h)/1080
    # brilho de lente em várias escalas + halo quente
    q=np.minimum(img,24); b=np.zeros_like(img); a=q; 
    pes=[.30,.26,.20,.14,.10]; 
    for k in range(5):
        a=cv2.resize(a,(max(1,a.shape[1]//2),max(1,a.shape[0]//2)),interpolation=cv2.INTER_AREA); g=cv2.GaussianBlur(a,(0,0),2.0); b+=pes[k]*cv2.resize(g,(w,h),interpolation=cv2.INTER_LINEAR)
    img=img*.945+b*.055+np.maximum(b-.9,0)*np.array([.035,.012,.004],np.float32)
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32); r2=((xx/w-.5)**2*(2.9 if w>h else 1.5)+(yy/h-.5)**2*(1.5 if w>h else 2.9)); img*=(1-.42*np.clip(r2/.9,0,1)**1.15)[...,None]
    x=agx(img.astype(np.float32)); 
    # cor: sombra fria, luz quente
    l=x.mean(-1,keepdims=True); x=x+np.array([-.010,.000,.014],np.float32)*(1-l)**3+np.array([.012,.003,-.014],np.float32)*l*l
    r=np.random.default_rng(n); gr=r.normal(size=(h,w)).astype(np.float32); gr=cv2.GaussianBlur(gr,(0,0),.62*max(s,.5)); gr/=gr.std(); x=x+(gr[...,None]*.0125*(1-.55*l))
    return (np.clip(x,0,1)*255+.5).astype(np.uint8)
def quadro(n,W=1920,H=1080,spp=8,bruto=False,tempo=False):
    t=n/c.FPS; T0=time.time(); k,cc,rr,sy,al,ro=c.quadro_bolas(t); lib.bolas(k,F(cc),F(rr),F(sy),F(al),F(ro)); C=c.camera(t)
    rgb=np.zeros((H,W,3),np.float32);alb=rgb.copy();nor=rgb.copy();dep=np.zeros((H,W),np.float32)
    lib.quadro(W,H,spp,n,F(C),ctypes.c_float(.009),F(rgb),F(alb),F(nor),F(dep)); T1=time.time()
    # fora de foco: albedo e normal também chegam limpos ao redutor de ruído
    Z=np.minimum(cv2.GaussianBlur(np.minimum(dep,30),(0,0),2),30); co=C[14]*np.abs(1/C[13]-1/np.maximum(Z,.05))*H*.5/C[12]; m=np.clip((co-2.0*min(W,H)/1080)/(5*min(W,H)/1080),0,1)[...,None]
    sg=3.2*min(W,H)/1080; alb=alb*(1-m)+cv2.GaussianBlur(alb,(0,0),sg)*m; nor=nor*(1-m)+cv2.GaussianBlur(nor,(0,0),sg)*m
    img=limpa(rgb,f32(alb),f32(nor)); T2=time.time()
    a,a2,s,b=c.poeira(t,.5/c.FPS); m=len(a); a,a2,s,b=f32(a[:m]),f32(a2[:m]),f32(s[:m]),f32(b[:m]*POE); lib.poeira(W,H,m,F(a),F(a2),F(s),F(b),F(C),F(dep),F(img))
    o=acaba(img,t,n)
    if tempo: print(n,'raios %.1f oidn %.1f resto %.1f'%(T1-T0,T2-T1,time.time()-T2),k,m,flush=True)
    return o
POE=1.0
