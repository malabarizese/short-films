// Traçador de luz do teste "Uma bola". Sala, sol pela janela, espelho, bolas.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#define PI 3.14159265f
typedef struct{float x,y,z;}V;
static inline V v(float a,float b,float c){V r={a,b,c};return r;}
static inline V add(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
static inline V sub(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
static inline V mul(V a,float s){return v(a.x*s,a.y*s,a.z*s);}
static inline V had(V a,V b){return v(a.x*b.x,a.y*b.y,a.z*b.z);}
static inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V nrm(V a){return mul(a,1.f/sqrtf(dot(a,a)));}
static inline V crs(V a,V b){return v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
static inline float cl(float x,float a,float b){return x<a?a:x>b?b:x;}
static inline float sst(float a,float b,float x){x=cl((x-a)/(b-a),0,1);return x*x*(3-2*x);}
static inline float mx(float a,float b,float t){return a+(b-a)*t;}
static inline uint32_t hs(uint32_t x){x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;x^=x>>16;return x;}
static inline float h2(int x,int y){return (hs((uint32_t)x*73856093u^hs((uint32_t)y*19349663u+17u))>>8)*(1.f/16777216.f);}
static float ns(float x,float y){float fx=floorf(x),fy=floorf(y);int i=(int)fx,j=(int)fy;x-=fx;y-=fy;x=x*x*(3-2*x);y=y*y*(3-2*y);
  return mx(mx(h2(i,j),h2(i+1,j),x),mx(h2(i,j+1),h2(i+1,j+1),x),y);}
static float fb(float x,float y,int o){float s=0,a=.5f;for(int k=0;k<o;k++){s+=a*ns(x,y);x=x*2.03f+17.3f;y=y*2.01f+9.1f;a*=.5f;}return s;}
/* ---- sala ---- */
static const float X0=-4,X1=6,Z0=-6,Z1=7,Y1=6;
static V L; static const V SOL={27.f,17.6f,9.6f}; static const V CEU={.95f,1.32f,1.78f};
static inline int janela(float y,float z){ // aberto?
  if(y<.46f||y>5.50f) return 0; float r=fmodf(y-.46f,.84f); if(r<.026f||r>.814f) return 0;
  float q=z+4.6f+.95f; if(q<0||q>2.4f*4) return 0; q=fmodf(q,2.4f); if(q>1.9f) return 0; if(q<.03f||q>1.87f) return 0; if(fabsf(q-.95f)<.026f) return 0; return 1;}
static inline int solVe(V p,V l){float t=(X0-p.x)/l.x; return janela(p.y+l.y*t,p.z+l.z*t);}
/* ---- textura do piso: larga (mips) e fina no centro ---- */
typedef struct{uint8_t r,g,b,ro;int8_t nx,nz;}Tx;
typedef struct{int n;int lv;Tx*m[14];float x0,z0,s;}Tex; static Tex TL,TF;
static float veio(float x,float z,V*alb,float*rug){
  float w=.112f; int i=(int)floorf(x/w); float lx=x-i*w; float off=h2(i,3)*2.1f; float len=1.75f; int j=(int)floorf((z+off)/len); float lz=z+off-j*len;
  float id=h2(i*7+1,j*13+5), id2=h2(i*3+9,j*5+2);
  float px=x+id*31.f, pz=z+id2*57.f;
  float wp=fb(px*6.f,pz*.75f,4)-.47f; float u=(lx-w*(.2f+.6f*id2))+wp*.10f+ .012f*(id-.5f)*lz;
  float fa=u*(210.f+170.f*id)+9.f*fb(px*5,pz*.55f,3); float an=.5f+.5f*sinf(fa); an=powf(an,2.2f)*(.25f+.95f*ns(px*46.f+u*30,pz*1.3f)); an=an*.75f+.25f*ns(px*260.f,pz*3.1f);
  float fi=ns(px*1500.f,pz*24.f), fi2=ns(px*520.f,pz*7.f); float po=sst(.70f,.86f,ns(px*1050.f,pz*30.f))*sst(.35f,.7f,an);
  float d=.62f+.55f*id; V a=v(.200f,.112f,.058f),b=v(.092f,.044f,.021f);
  float k=cl(an*.62f+.22f*(1-fi2)+.12f*(1-fi),0,1); V c=v(mx(a.x,b.x,k),mx(a.y,b.y,k),mx(a.z,b.z,k)); c=mul(c,d*(1.f-.55f*po));
  c.x*=1+.16f*(id2-.5f); c.z*=1-.25f*(id2-.5f);
  float e=fminf(fminf(lx,w-lx),fminf(lz,len-lz)); float g=sst(.0014f,.0004f,e), bev=sst(.0034f,.0010f,e);
  c=mul(c,1-.88f*g);
  // uso: verniz gasto, pó, riscos
  float ga=fb(x*2.1f+3,z*1.7f,5), su=fb(x*11.f,z*9.f+4,4);
  float ro=.20f+.20f*sst(.42f,.62f,ga)+.10f*(fi-.5f)+.14f*sst(.45f,.7f,su)+.12f*po;
  float po2=sst(.50f,.72f,su)*.05f; c=add(c,v(po2*.55f,po2*.50f,po2*.44f));
  *alb=c;*rug=cl(ro+.4f*g,.10f,.8f);
  return -.00075f*bev-.00006f*an-.000028f*po-.000014f*fi+.0011f*(fb(px*2.f,pz*.6f,2)-.4f)*.35f;}
static void gera(Tex*T,int n,float x0,float z0,float tam,int riscos){
  T->n=n;T->x0=x0;T->z0=z0;T->s=n/tam;float*h=malloc(4L*n*n);Tx*m=T->m[0]=malloc(sizeof(Tx)*(size_t)n*n);
  #pragma omp parallel for schedule(dynamic,16)
  for(int j=0;j<n;j++)for(int i=0;i<n;i++){V a;float r;size_t q=(size_t)j*n+i;h[q]=veio(x0+(i+.5f)/T->s,z0+(j+.5f)/T->s,&a,&r);
    m[q].r=(uint8_t)(sqrtf(cl(a.x,0,1))*255);m[q].g=(uint8_t)(sqrtf(cl(a.y,0,1))*255);m[q].b=(uint8_t)(sqrtf(cl(a.z,0,1))*255);m[q].ro=(uint8_t)(r*255);}
  for(int k=0;k<riscos;k++){float a=h2(k,71)*6.283f,x=h2(k,72)*n,y=h2(k,73)*n,le=(.01f+.16f*powf(h2(k,74),3))*T->s,cu=(h2(k,75)-.5f)*.9f/le,fo=.25f+.75f*h2(k,76);int N=(int)(le*1.5f);
    for(int s=0;s<N;s++){float w=fo*sinf(PI*s/N);a+=cu/1.5f;x+=cosf(a)/1.5f;y+=sinf(a)/1.5f;int i=(int)x,j=(int)y;if(i<1||j<1||i>=n-1||j>=n-1)break;size_t q=(size_t)j*n+i;h[q]-=.000022f*w;
      m[q].r=(uint8_t)cl(m[q].r+16*w,0,255);m[q].g=(uint8_t)cl(m[q].g+15*w,0,255);m[q].b=(uint8_t)cl(m[q].b+13*w,0,255);m[q].ro=(uint8_t)cl(m[q].ro+30*w,0,255);}}
  #pragma omp parallel for
  for(int j=0;j<n;j++)for(int i=0;i<n;i++){size_t q=(size_t)j*n+i;float dx=(h[(size_t)j*n+(i+1<n?i+1:i)]-h[(size_t)j*n+(i?i-1:0)])*T->s*.5f,dz=(h[(size_t)(j+1<n?j+1:j)*n+i]-h[(size_t)(j?j-1:0)*n+i])*T->s*.5f;m[q].nx=(int8_t)cl(-dx*180,-127,127);m[q].nz=(int8_t)cl(-dz*180,-127,127);}
  free(h);int l=0;for(int k=n;k>8&&l<12;k/=2,l++){int o=k/2;Tx*a=T->m[l],*b=T->m[l+1]=malloc(sizeof(Tx)*(size_t)o*o);
    #pragma omp parallel for
    for(int j=0;j<o;j++)for(int i=0;i<o;i++){Tx*p=a+(size_t)2*j*k+2*i,*q=p+k;Tx*d=b+(size_t)j*o+i;
      #define M4(f) ((p[0].f+p[1].f+q[0].f+q[1].f+2)>>2)
      d->r=M4(r);d->g=M4(g);d->b=M4(b);d->ro=M4(ro);d->nx=M4(nx);d->nz=M4(nz);}}
  T->lv=l;}
static void amostra(Tex*T,float x,float z,float pe,V*a,float*ro,V*n){ // pe: tamanho do pixel no chão
  float l=log2f(fmaxf(pe*T->s,1.f));int L0=(int)l;if(L0>T->lv)L0=T->lv;int k=T->n>>L0;float s=T->s/(1<<L0);
  float u=(x-T->x0)*s-.5f,w=(z-T->z0)*s-.5f;int i=(int)floorf(u),j=(int)floorf(w);u-=i;w-=j;float c[6]={0};
  for(int q=0;q<4;q++){int a1=i+(q&1),b1=j+(q>>1);a1=a1<0?0:a1>=k?k-1:a1;b1=b1<0?0:b1>=k?k-1:b1;Tx*p=T->m[L0]+(size_t)b1*k+a1;float g=((q&1)?u:1-u)*((q>>1)?w:1-w);c[0]+=g*p->r;c[1]+=g*p->g;c[2]+=g*p->b;c[3]+=g*p->ro;c[4]+=g*p->nx;c[5]+=g*p->nz;}
  *a=v(c[0]*c[0]/65025,c[1]*c[1]/65025,c[2]*c[2]/65025);*ro=c[3]/255;*n=nrm(v(c[4]/180,1,c[5]/180));}
/* ---- bolas ---- */
#define NB 300
typedef struct{V c[3];float r,sy[3];V alb;float R[9];V lo,hi;}B; static B bl[NB];static int nb;
typedef struct{V lo,hi;int a,b;}No;static No no[NB*2];static int nn,od[NB];
static int cmpAx;static int cmp(const void*a,const void*b){V p=bl[*(int*)a].c[1],q=bl[*(int*)b].c[1];float d=cmpAx==0?p.x-q.x:cmpAx==1?p.y-q.y:p.z-q.z;return d<0?-1:d>0;}
static int arv(int a,int b){int k=nn++;V lo=v(1e9,1e9,1e9),hi=v(-1e9,-1e9,-1e9);for(int i=a;i<b;i++){B*q=bl+od[i];lo=v(fminf(lo.x,q->lo.x),fminf(lo.y,q->lo.y),fminf(lo.z,q->lo.z));hi=v(fmaxf(hi.x,q->hi.x),fmaxf(hi.y,q->hi.y),fmaxf(hi.z,q->hi.z));}
  no[k].lo=lo;no[k].hi=hi;if(b-a<=2){no[k].a=-a-1;no[k].b=b-a;return k;}V d=sub(hi,lo);cmpAx=d.x>d.y&&d.x>d.z?0:d.y>d.z?1:2;qsort(od+a,b-a,sizeof(int),cmp);int m=(a+b)/2;int l=arv(a,m),r=arv(m,b);no[k].a=l;no[k].b=r;return k;}
#define GX 48
static int gc[GX*GX],gl[GX*GX][40];
void bolas(int n,const float*c,const float*r,const float*sy,const float*alb,const float*rot){nb=n;
  for(int i=0;i<n;i++){B*b=bl+i;b->r=r[i];b->alb=v(alb[i*3],alb[i*3+1],alb[i*3+2]);memcpy(b->R,rot+9*i,36);b->lo=v(1e9,1e9,1e9);b->hi=v(-1e9,-1e9,-1e9);
    for(int k=0;k<3;k++){const float*p=c+(i*3+k)*3;b->c[k]=v(p[0],p[1],p[2]);b->sy[k]=sy[i*3+k];float R=b->r*1.12f;b->lo=v(fminf(b->lo.x,p[0]-R),fminf(b->lo.y,p[1]-R),fminf(b->lo.z,p[2]-R));b->hi=v(fmaxf(b->hi.x,p[0]+R),fmaxf(b->hi.y,p[1]+R),fmaxf(b->hi.z,p[2]+R));}od[i]=i;}
  nn=0;if(n)arv(0,n);memset(gc,0,sizeof gc);
  for(int i=0;i<n;i++){V p=bl[i].c[1];if(p.y>.6f)continue;int x0=(int)((p.x-.4f+3)*8),x1=(int)((p.x+.4f+3)*8),z0=(int)((p.z-.4f+3)*8),z1=(int)((p.z+.4f+3)*8);for(int z=z0;z<=z1;z++)for(int x=x0;x<=x1;x++)if(x>=0&&z>=0&&x<GX&&z<GX&&gc[z*GX+x]<40)gl[z*GX+x][gc[z*GX+x]++]=i;}}
static inline void onde(const B*b,float tm,V*c,float*sy){int k=tm>=.5f;float f=tm*2-k;const V*p=b->c+k;*c=v(mx(p[0].x,p[1].x,f),mx(p[0].y,p[1].y,f),mx(p[0].z,p[1].z,f));*sy=mx(b->sy[k],b->sy[k+1],f);}
static inline float esf(const B*b,V o,V d,float tm,float tmax){V c;float sy;onde(b,tm,&c,&sy);float iy=1.f/sy,ix=sqrtf(sy);V oc=v((o.x-c.x)*ix,(o.y-c.y)*iy,(o.z-c.z)*ix),D=v(d.x*ix,d.y*iy,d.z*ix);
  float A=dot(D,D),h=dot(oc,D)/A;V q=sub(oc,mul(D,h));float di=b->r*b->r-dot(q,q);if(di<0)return -1;di=sqrtf(di/A);float t=-h-di;if(t>1e-4f&&t<tmax)return t;return -1;}
static int bola(V o,V d,float tm,float*T,int qq){if(!nb)return -1;V in=v(1/d.x,1/d.y,1/d.z);int st[32],s=0,best=-1;st[s++]=0;while(s){No*q=no+st[--s];
    float a=(q->lo.x-o.x)*in.x,b=(q->hi.x-o.x)*in.x,t0=fminf(a,b),t1=fmaxf(a,b);a=(q->lo.y-o.y)*in.y;b=(q->hi.y-o.y)*in.y;t0=fmaxf(t0,fminf(a,b));t1=fminf(t1,fmaxf(a,b));a=(q->lo.z-o.z)*in.z;b=(q->hi.z-o.z)*in.z;t0=fmaxf(t0,fminf(a,b));t1=fminf(t1,fmaxf(a,b));
    if(t1<0||t0>t1||t0>*T)continue;if(q->a<0){int i0=-q->a-1;for(int i=i0;i<i0+q->b;i++){float t=esf(bl+od[i],o,d,tm,*T);if(t>0){*T=t;best=od[i];if(qq)return best;}}}else{st[s++]=q->a;st[s++]=q->b;}}return best;}
/* ---- luz indireta assada ---- */
#define NL 48
static float lm[6][NL][NL][3];
static inline V irr(int f,float u,float w){u=cl(u*NL-.5f,0,NL-1.001f);w=cl(w*NL-.5f,0,NL-1.001f);int i=(int)u,j=(int)w;u-=i;w-=j;float o[3];for(int c=0;c<3;c++)o[c]=mx(mx(lm[f][j][i][c],lm[f][j][i+1][c],u),mx(lm[f][j+1][i][c],lm[f][j+1][i+1][c],u),w);return v(o[0],o[1],o[2]);}
typedef struct{float t;V p,n,alb;float ro;int tipo;V E;}H; // tipo 0 difuso 1 espelho 2 ceu 3 bola 4 piso
static void sala(V o,V d,float pe,H*h,int simples){
  float tx=d.x>0?(X1-o.x)/d.x:(X0-o.x)/d.x,ty=d.y>0?(Y1-o.y)/d.y:-o.y/d.y,tz=d.z>0?(Z1-o.z)/d.z:(Z0-o.z)/d.z;if(d.x==0)tx=1e9;if(d.y==0)ty=1e9;if(d.z==0)tz=1e9;
  h->ro=.9f;h->tipo=0;
  if(ty<=tx&&ty<=tz){V p=add(o,mul(d,ty));h->t=ty;h->p=p;float u=(p.x-X0)/10,w=(p.z-Z0)/13;
    if(d.y<0){h->tipo=4;h->E=irr(0,u,w);if(simples){h->n=v(0,1,0);h->alb=v(.125f,.068f,.034f);h->ro=.4f;return;}
      float P=pe*ty/fmaxf(.12f,-d.y)*.6f;if(fabsf(p.x)<.69f&&fabsf(p.z)<.69f)amostra(&TF,p.x,p.z,P,&h->alb,&h->ro,&h->n);else amostra(&TL,p.x,p.z,P,&h->alb,&h->ro,&h->n);}
    else{h->n=v(0,-1,0);float b=fmodf(p.z+20,1.6f)<.2f?.35f:1;h->alb=mul(v(.13f,.12f,.11f),b);h->E=irr(1,u,w);}return;}
  if(tx<=tz){V p=add(o,mul(d,tx));h->t=tx;h->p=p;float u=(p.z-Z0)/13,w=p.y/Y1;if(d.x<0){h->n=v(1,0,0);h->E=irr(2,u,w);if(janela(p.y,p.z)){h->tipo=2;return;}}else{h->n=v(-1,0,0);h->E=irr(3,u,w);}}
  else{V p=add(o,mul(d,tz));h->t=tz;h->p=p;float u=(p.x-X0)/10,w=p.y/Y1;if(d.z<0){h->n=v(0,0,1);h->E=irr(4,u,w);
      if(p.x>-2.6f&&p.x<4.6f&&p.y>.32f&&p.y<2.9f){float q=fmodf(p.x+2.6f,1.44f);if(q>.006f&&q<1.434f&&p.x>-2.56f&&p.x<4.56f&&p.y>.36f&&p.y<2.86f){h->tipo=1;return;}h->alb=v(.05f,.035f,.025f);return;}}else{h->n=v(0,0,-1);h->E=irr(5,u,w);}}
  // reboco
  {V p=h->p;float a=fabsf(h->n.x)>.5f?p.z:p.x;float m=simples?.5f:fb(a*1.3f+9,p.y*1.1f,5),f=simples?.5f:fb(a*22,p.y*22,3);V c=v(.098f,.112f,.126f);c=mul(c,.72f+.5f*m+.16f*f);if(m<.36f&&!simples)c=add(c,mul(v(.055f,.050f,.045f),sst(.37f,.27f,m)));if(p.y<.16f)c=v(.075f,.055f,.042f);if(p.y>.155f&&p.y<.165f)c=mul(c,.4f);h->alb=c;}}
static void barra(V o,V d,H*h){ // barra de balé
  for(int k=0;k<2;k++){float y=k?.72f:1.08f,z=Z0+.22f,oy=o.y-y,oz=o.z-z,A=d.y*d.y+d.z*d.z,b=(oy*d.y+oz*d.z)/A,c=(oy*oy+oz*oz-.021f*.021f)/A,D=b*b-c;if(D<0)continue;float t=-b-sqrtf(D);if(t<1e-3f||t>h->t)continue;float x=o.x+d.x*t;if(x<-2.9f||x>4.9f)continue;
    h->t=t;h->p=add(o,mul(d,t));h->n=nrm(v(0,h->p.y-y,h->p.z-z));h->alb=v(.22f,.115f,.05f);h->ro=.35f;h->tipo=0;h->E=mul(irr(4,(x-X0)/10,.2f),1.f);}}
static void raio(V o,V d,float tm,float pe,H*h,int simples){sala(o,d,pe,h,simples);if(d.z<0||h->p.z<Z0+.3f||o.z<Z0+.4f)barra(o,d,h);float T=h->t;int k=bola(o,d,tm,&T,0);
  if(k>=0){B*b=bl+k;V c;float sy;onde(b,tm,&c,&sy);h->t=T;h->p=add(o,mul(d,T));V q=sub(h->p,c);V u=nrm(v(q.x,q.y/sy,q.z));V n=nrm(v(q.x*sy,q.y/(sy*sy),q.z*sy));h->tipo=3;h->alb=b->alb;h->ro=.24f;h->n=n;h->E=v(0,0,0);
    if(!simples){float*R=b->R;V l=v(R[0]*u.x+R[3]*u.y+R[6]*u.z,R[1]*u.x+R[4]*u.y+R[7]*u.z,R[2]*u.x+R[5]*u.y+R[8]*u.z); // local
      float a=fb(l.x*5+l.y*3+20,l.z*5-l.y*2+7,4),f=ns(l.x*70+l.y*31,l.z*70+l.y*23),ff=ns(l.x*190+l.y*77,l.z*190-l.y*63);
      float se=sst(.013f,.004f,fabsf(l.y)); h->alb=mul(h->alb,(.90f+.2f*a)*(1-.35f*se));
      float po=sst(.50f,.70f,a)*.8f*f; h->alb=add(mul(h->alb,1-.14f*po),mul(v(.30f,.27f,.23f),.14f*po)); h->ro=cl(.21f+.22f*sst(.40f,.65f,a)+.10f*(f-.5f)+.2f*se,.12f,.7f);
      float e=.035f*(f-.5f)+.05f*(ff-.5f); V t=nrm(crs(n,v(.3f,.8f,.5f))),bt=crs(n,t); h->n=nrm(add(n,add(mul(t,e),mul(bt,.05f*(ns(l.z*180+9,l.x*180+l.y*90)-.5f)))));}}}
static inline float Ds(float a2,float nh){float d=nh*nh*(a2-1)+1;return a2/(PI*d*d);}
static inline float espec(V n,V vi,V l,float ro,float f0){V h=nrm(add(vi,l));float a=ro*ro,a2=a*a,nh=cl(dot(n,h),0,1),nv=cl(dot(n,vi),.02f,1),nl=cl(dot(n,l),0,1),vh=cl(dot(vi,h),0,1);float k=a*.5f,G=1/((nv*(1-k)+k)*(nl*(1-k)+k)*4);float F=f0+(1-f0)*powf(1-vh,5);return fminf(Ds(a2,nh)*G*F,60.f);}
static inline V base(V n,float a,float b,float c){float s=n.z>=0?1:-1,q=-1/(s+n.z),r=n.x*n.y*q;V t=v(1+s*n.x*n.x*q,s*r,-s*n.x),u=v(r,s+n.y*n.y*q,-n.y);return add(add(mul(t,a),mul(u,b)),mul(n,c));}
static inline float sombra(V p,V n,V l,float tm){if(!solVe(p,l))return 0;float T=1e9;return bola(add(p,mul(n,2e-4f)),l,tm,&T,1)<0;}
static inline float oclu(V p){int x=(int)((p.x+3)*8),z=(int)((p.z+3)*8);if(p.x<-3||p.z<-3||x>=GX||z>=GX)return 1;int c=z*GX+x;float a=1;for(int k=0;k<gc[c];k++){B*b=bl+gl[c][k];V d=sub(b->c[1],p);float r2=dot(d,d),r=b->r;if(d.y>0)a*=1-fminf(.96f,d.y*r*r/(r2*sqrtf(r2)+1e-9f));}return a;}
typedef struct{uint32_t h;int s,N;int d;}Rg;
static inline void r2(Rg*g,float*a,float*b){uint32_t k=hs(g->h+(uint32_t)g->d*0x9E3779B9u);g->d++;int s=g->s^(k&(g->N-1));uint32_t k2=hs(k+77);float x=(k>>8)*(1.f/16777216)+(s+.5f)*.754877666f,y=(k2>>8)*(1.f/16777216)+(s+.5f)*.569840291f;*a=x-floorf(x);*b=y-floorf(y);}
static inline V solj(Rg*g){float a,b;r2(g,&a,&b);float r=.0125f*sqrtf(a);return nrm(add(L,base(L,r*cosf(6.2832f*b),r*sinf(6.2832f*b),0)));}
static V simples(H*h,V d,float tm,Rg*g,int esp){ // radiância de um ponto visto em reflexo/ricochete
  if(h->tipo==2)return CEU;V l=solj(g);float nl=dot(h->n,l);V E=h->E;if(h->tipo==3){V b=irr(0,(h->p.x-X0)/10,(h->p.z-Z0)/13);float k=.5f-.5f*h->n.y;E=add(mul(b,.75f+.2f*h->n.y),mul(v(1.6f,.85f,.4f),k*sst(.8f,.0f,h->p.y)));}else if(h->tipo==4)E=mul(E,oclu(h->p));
  float s=nl>0?sombra(h->p,h->n,l,tm):0;V c=mul(had(h->alb,add(E,mul(SOL,nl*s))),1/PI);if(esp&&s>0)c=add(c,mul(SOL,nl*s*fminf(espec(h->n,mul(d,-1),l,h->ro,.04f),14.f)));return c;}
static V cor(V o,V d,float tm,float pe,Rg*g,V*A,V*N,float*Z){
  H h;V th=v(1,1,1);raio(o,d,tm,pe,&h,0);*Z=h.t;float ac=0;
  for(int k=0;k<2&&h.tipo==1;k++){float m=fb(h.p.x*2.3f,h.p.y*2.3f,4);float q=.80f-.25f*sst(.55f,.75f,m);th=had(th,v(q*.95f,q,q*.97f));o=add(h.p,mul(h.n,1e-3f));float e=.0025f*(ns(h.p.x*3,h.p.y*3)-.5f);d=nrm(v(d.x+e,d.y,-d.z));ac+=h.t;raio(o,d,tm,pe*1.f,&h,0);h.t+=0;}
  if(ac==0)*Z=h.t;else *Z=ac+h.t;
  if(h.tipo==2){*A=v(1,1,1);*N=v(0,0,0);return had(th,CEU);}
  *A=had(th,h.alb);*N=h.n;V vi=mul(d,-1);V c=v(0,0,0);V l=solj(g);float nl=dot(h.n,l);float s=nl>-.25f?sombra(h.p,h.n,l,tm):0;
  float ndl=h.tipo==3?cl((nl+.12f)/1.12f,0,1):cl(nl,0,1);if(h.tipo==3&&nl<0)s=nl>-.12f?solVe(h.p,l):0;
  V E=h.E;
  if(h.tipo==4)E=mul(E,oclu(h.p));
  if(h.tipo==3){float a,b;r2(g,&a,&b);float r=sqrtf(a);V w=base(h.n,r*cosf(6.2832f*b),r*sinf(6.2832f*b),sqrtf(1-a));H q;raio(add(h.p,mul(h.n,3e-4f)),w,tm,pe,&q,1);V Li=q.tipo==1?v(.35f,.38f,.4f):simples(&q,w,tm,g,0);E=mul(v(fminf(Li.x,9),fminf(Li.y,9),fminf(Li.z,9)),PI);}
  c=add(c,mul(had(h.alb,add(E,mul(SOL,ndl*s))),1/PI));
  if(nl>0&&s>0)c=add(c,mul(SOL,nl*s*espec(h.n,vi,l,h.ro,.04f)));
  if(h.ro<.75f){float a,b;r2(g,&a,&b);float al=h.ro*h.ro,c2=(1-a)/(1+(al*al-1)*a),ct=sqrtf(c2),st=sqrtf(1-c2);V m=base(h.n,st*cosf(6.2832f*b),st*sinf(6.2832f*b),ct);float vm=dot(vi,m);if(vm>0){V r=sub(mul(m,2*vm),vi);if(dot(r,h.n)>0){float F=.04f+.96f*powf(1-vm,5)*(1-.6f*h.ro);H q;V oo=add(h.p,mul(h.n,3e-4f));if(r.y<0&&h.tipo==4)r.y=-r.y;raio(oo,r,tm,pe*4,&q,1);if(q.tipo==1){oo=add(q.p,mul(q.n,1e-3f));r.z=-r.z;raio(oo,r,tm,pe,&q,1);}V Li=simples(&q,r,tm,g,1);c=add(c,mul(Li,F));}}}
  return had(th,c);}
void prepara(int nf,int nl){L=nrm(v(-.78f,.50f,-.36f));gera(&TL,nl,-6.5f,-6.5f,13.6f,900);gera(&TF,nf,-.7f,-.7f,1.4f,420);
  nb=0;static float nv[6][NL][NL][3];memset(lm,0,sizeof lm);
  #pragma omp parallel for collapse(2) schedule(dynamic,4)
  for(int f=0;f<6;f++)for(int j=0;j<NL;j++)for(int i=0;i<NL;i++){float u=(i+.5f)/NL,w=(j+.5f)/NL;V p,n;if(f==0){p=v(X0+10*u,.001f,Z0+13*w);n=v(0,1,0);}else if(f==1){p=v(X0+10*u,Y1-.001f,Z0+13*w);n=v(0,-1,0);}else if(f==2){p=v(X0+.001f,Y1*w,Z0+13*u);n=v(1,0,0);}else if(f==3){p=v(X1-.001f,Y1*w,Z0+13*u);n=v(-1,0,0);}else if(f==4){p=v(X0+10*u,Y1*w,Z0+.001f);n=v(0,0,1);}else{p=v(X0+10*u,Y1*w,Z1-.001f);n=v(0,0,-1);}
    V S=v(0,0,0);int K=1500;uint32_t sd=hs(f*999983+j*4099+i);for(int k=0;k<K;k++){V o=p,nn_=n,t=v(1,1,1);for(int b=0;b<5;b++){sd=hs(sd+k+b);float a=(sd>>8)/16777216.f;sd=hs(sd+13);float c=(sd>>8)/16777216.f,r=sqrtf(a);V d=base(nn_,r*cosf(6.2832f*c),r*sinf(6.2832f*c),sqrtf(1-a));H h;sala(o,d,.01f,&h,1);if(h.tipo==2){S=add(S,had(t,CEU));break;}if(h.tipo==1){t=mul(t,.78f);o=add(h.p,v(0,0,1e-3f));d.z=-d.z;sala(o,d,.01f,&h,1);if(h.tipo==2){S=add(S,had(t,CEU));break;}}
        t=had(t,h.alb);float nl_=dot(h.n,L);if(nl_>0&&solVe(h.p,L))S=add(S,mul(had(t,SOL),nl_/PI));o=add(h.p,mul(h.n,1e-3f));nn_=h.n;}}
    nv[f][j][i][0]=S.x*PI/K;nv[f][j][i][1]=S.y*PI/K;nv[f][j][i][2]=S.z*PI/K;}
  for(int f=0;f<6;f++)for(int j=0;j<NL;j++)for(int i=0;i<NL;i++)for(int c=0;c<3;c++){float s=0,w=0;for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){int a=i+x,b=j+y;if(a<0||b<0||a>=NL||b>=NL)continue;float q=(x?1:2)*(y?1:2);s+=q*nv[f][b][a][c];w+=q;}lm[f][j][i][c]=s/w;}}
// cam: pos dir dirx diry (12) + tan(fov/2), foco, raio da lente ; duas poses (inicio e fim do obturador)
void quadro(int W,int H_,int N,int fr,const float*cam,float nev,float*rgb,float*alb,float*nor,float*dep){
  #pragma omp parallel for schedule(dynamic,4)
  for(int y=0;y<H_;y++)for(int x=0;x<W;x++){V S=v(0,0,0),SA=S,SN=S;float SZ=1e9;for(int s=0;s<N;s++){Rg g={hs(x*1973u+hs(y*9277u+hs(fr*26699u+5))),s,N,0};float a,b,c,e,tm,u;r2(&g,&a,&b);r2(&g,&c,&e);r2(&g,&tm,&u);
      float C[15];for(int k=0;k<15;k++)C[k]=mx(cam[k],cam[15+k],tm);V o=v(C[0],C[1],C[2]),f=v(C[3],C[4],C[5]),r=v(C[6],C[7],C[8]),p=v(C[9],C[10],C[11]);float tf=C[12];
      // filtro de reconstrução (tenda)
      float dx=a<.5f?sqrtf(2*a)-1:1-sqrtf(2-2*a),dy=b<.5f?sqrtf(2*b)-1:1-sqrtf(2-2*b);
      float px=(2*(x+.5f+dx*.8f)/W-1)*tf*W/H_,py=(1-2*(y+.5f+dy*.8f)/H_)*tf;V d=add(f,add(mul(r,px),mul(p,py)));V foc=add(o,mul(d,C[13]));float R=C[14]*sqrtf(c);V oo=add(o,add(mul(r,R*cosf(6.2832f*e)),mul(p,R*sinf(6.2832f*e))));d=nrm(sub(foc,oo));
      V A,Nn;float Z;V q=cor(oo,d,tm,2*tf/H_,&g,&A,&Nn,&Z);
      // ar com poeira: um ponto por raio
      if(nev>0){float D=fminf(Z,9.f),t=u*D;V m=add(oo,mul(d,t));if(m.z>Z0){V l=solj(&g);if(solVe(m,l)){float T=1e9;if(bola(m,l,tm,&T,1)<0){float mu=dot(d,l),gg=.55f,ph=(1-gg*gg)/(4*PI*powf(1+gg*gg-2*gg*mu,1.5f));q=add(q,mul(SOL,nev*D*ph));}}q=add(q,mul(CEU,nev*D*.02f));}}
      float mxv=fmaxf(q.x,fmaxf(q.y,q.z));if(!(mxv<1e8f))continue;if(mxv>40)q=mul(q,40/mxv);S=add(S,q);SA=add(SA,A);SN=add(SN,Nn);SZ=fminf(SZ,Z);}
    long i=((long)y*W+x)*3;float k=1.f/N;rgb[i]=S.x*k;rgb[i+1]=S.y*k;rgb[i+2]=S.z*k;alb[i]=cl(SA.x*k,0,1);alb[i+1]=cl(SA.y*k,0,1);alb[i+2]=cl(SA.z*k,0,1);nor[i]=SN.x*k;nor[i+1]=SN.y*k;nor[i+2]=SN.z*k;dep[(long)y*W+x]=SZ;}}
// grãos de poeira: pos inicio/fim, tamanho, brilho
void poeira(int W,int H_,int n,const float*p0,const float*p1,const float*tam,const float*bri,const float*C,const float*dep,float*rgb){V o=v(C[0],C[1],C[2]),f=v(C[3],C[4],C[5]),r=v(C[6],C[7],C[8]),p=v(C[9],C[10],C[11]);float k=H_*.5f/C[12];
  for(int i=0;i<n;i++){V a=v(p0[i*3],p0[i*3+1],p0[i*3+2]),b=v(p1[i*3],p1[i*3+1],p1[i*3+2]);if(a.y<.0005f)continue;if(!solVe(a,L))continue;float T=1e9;if(bola(a,L,.5f,&T,1)>=0)continue;V da=sub(a,o),db=sub(b,o);float za=dot(da,f),zb=dot(db,f);if(za<.06f||zb<.06f)continue;
    float x0=W*.5f+dot(da,r)/za*k,y0=H_*.5f-dot(da,p)/za*k,x1=W*.5f+dot(db,r)/zb*k,y1=H_*.5f-dot(db,p)/zb*k;float coc=C[14]*fabsf(1/C[13]-1/za)*k,sz=tam[i]/za*k;float R=sqrtf(coc*coc+sz*sz*.25f+.36f);if(R>70)continue;if(x0<-R||y0<-R||x0>W+R||y0>H_+R)continue;
    V d=nrm(da);float mu=dot(d,L),g=.72f,ph=(1-g*g)/(4*PI*powf(1+g*g-2*g*mu,1.5f));float I=bri[i]*sz*sz*ph/(PI*R*R);int ns_=1+(int)(hypotf(x1-x0,y1-y0)/fmaxf(R*.7f,.7f));if(ns_>40)ns_=40;I/=ns_;
    for(int s=0;s<ns_;s++){float q=(s+.5f)/ns_,cx=mx(x0,x1,q),cy=mx(y0,y1,q);int xa=(int)(cx-R-1),xb=(int)(cx+R+2),ya=(int)(cy-R-1),yb=(int)(cy+R+2);xa=xa<0?0:xa;ya=ya<0?0:ya;xb=xb>W?W:xb;yb=yb>H_?H_:yb;for(int y=ya;y<yb;y++)for(int x=xa;x<xb;x++){float e=hypotf(x+.5f-cx,y+.5f-cy),w=cl(R-e+.5f,0,1);if(w<=0||dep[(long)y*W+x]<za-.01f)continue;long j=((long)y*W+x)*3;w*=I;rgb[j]+=SOL.x*w;rgb[j+1]+=SOL.y*w;rgb[j+2]+=SOL.z*w;}}}}
