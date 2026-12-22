// Build: clang --target=wasm32 -O3 -msimd128 -nostdlib -ffreestanding -fno-builtin -Wl,--no-entry -Wl,--initial-memory=2097152 -Wl,--strip-all -o cpu.wasm cpu.c
// GPT-2 small on the CPU: int4 weights x int16 activations, WASM SIMD, one row at a time.
#include <wasm_simd128.h>
#include <stdint.h>
#define EX(n) __attribute__((export_name(#n)))
typedef v128_t v;
enum { D=768, H=12, L=12, F=3072, VP=50260, CTX=1024 };
extern unsigned char __heap_base;
static uint32_t top;
void *memset(void*d,int c,unsigned long n){unsigned char*p=d;while(n--)*p++=c;return d;}
void *memcpy(void*d,const void*s,unsigned long n){unsigned char*p=d;const unsigned char*q=s;while(n--)*p++=*q++;return d;}
EX(alloc) void* alloc(uint32_t n){ if(!top) top=(uint32_t)&__heap_base; top=(top+63)&~63u; uint32_t p=top; top+=n;
  uint32_t have=__builtin_wasm_memory_size(0)*65536u; if(top>have) if(__builtin_wasm_memory_grow(0,(top-have+65535)/65536)==(unsigned long)-1) return 0; return (void*)p; }

static float half(uint16_t h){ uint32_t s=(h&0x8000u)<<16,e=(h>>10)&31,m=h&1023; union{uint32_t u;float f;}r;
  if(!e){ r.f=m*5.9604644775390625e-8f; r.u|=s; return r.f; } r.u=s|((e+112)<<23)|(m<<13); return r.f; }
// GPU layout (word per 8 rows of K, columns adjacent) -> one 16-byte group per 32 rows of K, columns contiguous.
EX(pack4) void pack4(const uint32_t*src,const uint16_t*sc,uint8_t*dst,float*ds,int N,int K){
  int B=K/32; for(int n=0;n<N;n++) for(int b=0;b<B;b++){ uint8_t*o=dst+(n*B+b)*16; uint8_t w[32];
    for(int g=0;g<4;g++){ uint32_t x=src[(b*4+g)*N+n]; for(int j=0;j<8;j++) w[g*8+j]=(x>>(4*j))&15; }
    for(int i=0;i<16;i++) o[i]=w[i]|(w[16+i]<<4); ds[n*B+b]=half(sc[b*N+n]); } }
EX(pack8) void pack8(const uint8_t*src,int8_t*dst){
  for(int g=0;g<D/4;g++) for(int n=0;n<VP;n++) for(int j=0;j<4;j++) dst[n*D+g*4+j]=src[(g*VP+n)*4+j]; }

static int16_t xq[F] __attribute__((aligned(16)));
static float xs[F/32] __attribute__((aligned(16)));
static inline float hmax(v m){ float a=wasm_f32x4_extract_lane(m,0),b=wasm_f32x4_extract_lane(m,1),c=wasm_f32x4_extract_lane(m,2),d=wasm_f32x4_extract_lane(m,3); if(b>a)a=b; if(c>a)a=c; return d>a?d:a; }
// int16 with its own scale per 32 values, so GPT-2's few huge channels do not cost the others precision.
static void quant(const float*x,int K){ for(int b=0;b<K/32;b++,x+=32){ v m=wasm_f32x4_splat(0); for(int i=0;i<32;i+=4) m=wasm_f32x4_max(m,wasm_f32x4_abs(wasm_v128_load(x+i)));
  float a=hmax(m); if(a==0)a=1; v S=wasm_f32x4_splat(32767.f/a); xs[b]=a/32767.f;
  for(int i=0;i<32;i+=8) wasm_v128_store(xq+b*32+i,wasm_i16x8_narrow_i32x4(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(x+i),S))),wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(x+i+4),S))))); } }
static inline float hs(v a){ return wasm_f32x4_extract_lane(a,0)+wasm_f32x4_extract_lane(a,1)+wasm_f32x4_extract_lane(a,2)+wasm_f32x4_extract_lane(a,3); }
static void mv4(const float*x,const uint8_t*w,const float*sc,const float*bias,float*y,int N,int K,int add){
  quant(x,K); int B=K/32;
  for(int n=0;n<N;n++){ v acc=wasm_f32x4_splat(0); const uint8_t*p=w+n*B*16; const float*s=sc+n*B; const int16_t*q=xq;
    for(int b=0;b<B;b++,p+=16,q+=32){ v r=wasm_v128_load(p),lo=wasm_i8x16_shr(wasm_i8x16_shl(r,4),4),hi=wasm_i8x16_shr(r,4);
      v t=wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(lo),wasm_v128_load(q));
      t=wasm_i32x4_add(t,wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(lo),wasm_v128_load(q+8)));
      t=wasm_i32x4_add(t,wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(hi),wasm_v128_load(q+16)));
      t=wasm_i32x4_add(t,wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(hi),wasm_v128_load(q+24)));
      acc=wasm_f32x4_add(acc,wasm_f32x4_mul(wasm_f32x4_convert_i32x4(t),wasm_f32x4_splat(s[b]*xs[b]))); }
    float o=hs(acc)+bias[n]; if(add) y[n]+=o; else y[n]=o; } }

static inline v vexp(v x){ x=wasm_f32x4_max(wasm_f32x4_splat(-87.f),wasm_f32x4_min(wasm_f32x4_splat(88.f),x));
  v n=wasm_f32x4_nearest(wasm_f32x4_mul(x,wasm_f32x4_splat(1.44269504088896341f)));
  v r=wasm_f32x4_sub(wasm_f32x4_sub(x,wasm_f32x4_mul(n,wasm_f32x4_splat(0.693359375f))),wasm_f32x4_mul(n,wasm_f32x4_splat(-2.12194440e-4f)));
#define P(c) y=wasm_f32x4_add(wasm_f32x4_mul(y,r),wasm_f32x4_splat(c))
  v y=wasm_f32x4_splat(1.9875691500E-4f); P(1.3981999507E-3f);P(8.3334519073E-3f);P(4.1665795894E-2f);P(1.6666665459E-1f);P(5.0000001201E-1f);P(1.f);P(1.f);
  return wasm_f32x4_mul(y,wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n),wasm_i32x4_splat(127)),23)); }
static void gelu(float*x,int n){ v one=wasm_f32x4_splat(1),two=wasm_f32x4_splat(2);
  for(int i=0;i<n;i+=4){ v a=wasm_v128_load(x+i); v u=wasm_f32x4_mul(wasm_f32x4_splat(0.7978845608f),wasm_f32x4_add(a,wasm_f32x4_mul(wasm_f32x4_splat(0.044715f),wasm_f32x4_mul(a,wasm_f32x4_mul(a,a)))));
    u=wasm_f32x4_max(wasm_f32x4_splat(-15),wasm_f32x4_min(wasm_f32x4_splat(15),u)); // 0.5(1+tanh u) = 1/(1+exp(-2u))
    wasm_v128_store(x+i,wasm_f32x4_div(a,wasm_f32x4_add(one,vexp(wasm_f32x4_neg(wasm_f32x4_mul(two,u)))))); } }
static void lnorm(const float*x,const float*g,float*y){ v s=wasm_f32x4_splat(0); for(int i=0;i<D;i+=4) s=wasm_f32x4_add(s,wasm_v128_load(x+i));
  v m=wasm_f32x4_splat(hs(s)/D),q=wasm_f32x4_splat(0); for(int i=0;i<D;i+=4){ v d=wasm_f32x4_sub(wasm_v128_load(x+i),m); q=wasm_f32x4_add(q,wasm_f32x4_mul(d,d)); }
  v r=wasm_f32x4_splat(1.f/__builtin_sqrtf(hs(q)/D+1e-5f));
  for(int i=0;i<D;i+=4) wasm_v128_store(y+i,wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(x+i),m),r),wasm_v128_load(g+i)),wasm_v128_load(g+D+i))); }

// Tables filled in by the loader. Layer slots: ln1 ln2 | attn w,s,b | proj w,s,b | fc w,s,b | out w,s,b
static uint32_t T[L][14]; static int8_t*wte; static float*wts,*wpe,*lnf,*kk,*vv;
EX(table) uint32_t* table(void){ return &T[0][0]; }
EX(setup) void setup(int8_t*a,float*b,float*c,float*d){ wte=a;wts=b;wpe=c;lnf=d; kk=alloc(L*CTX*D*4); vv=alloc(L*CTX*D*4); }
static float X[D] __attribute__((aligned(16))),Y[D] __attribute__((aligned(16))),Q[3*D] __attribute__((aligned(16))),A[D] __attribute__((aligned(16))),G[F] __attribute__((aligned(16))),S[CTX+4] __attribute__((aligned(16)));
EX(xptr) float* xptr(void){ return X; }
EX(embed) void embed(int tok,int pos){ for(int i=0;i<D;i++) X[i]=wte[tok*D+i]*wts[tok]+wpe[pos*D+i]; }
#define f(i) ((float*)t[i])
EX(layer) void layer(int l,int pos){ uint32_t*t=T[l]; int n=pos+1;
  lnorm(X,f(0),Y); mv4(Y,(uint8_t*)t[2],f(3),f(4),Q,3*D,D,0);
  float*k=kk+l*CTX*D,*u=vv+l*CTX*D; memcpy(k+pos*D,Q+D,D*4); memcpy(u+pos*D,Q+2*D,D*4);
  for(int h=0;h<H;h++){ const float*q=Q+h*64; float m=-1e30f;
    for(int j=0;j<n;j++){ const float*r=k+j*D+h*64; v a=wasm_f32x4_splat(0),b=a,c=a,d=a;
      for(int i=0;i<64;i+=16){ a=wasm_f32x4_add(a,wasm_f32x4_mul(wasm_v128_load(q+i),wasm_v128_load(r+i))); b=wasm_f32x4_add(b,wasm_f32x4_mul(wasm_v128_load(q+i+4),wasm_v128_load(r+i+4)));
        c=wasm_f32x4_add(c,wasm_f32x4_mul(wasm_v128_load(q+i+8),wasm_v128_load(r+i+8))); d=wasm_f32x4_add(d,wasm_f32x4_mul(wasm_v128_load(q+i+12),wasm_v128_load(r+i+12))); }
      S[j]=hs(wasm_f32x4_add(wasm_f32x4_add(a,b),wasm_f32x4_add(c,d)))*.125f; if(S[j]>m)m=S[j]; }
    v M=wasm_f32x4_splat(m); for(int j=0;j<n;j+=4) wasm_v128_store(S+j,vexp(wasm_f32x4_sub(wasm_v128_load(S+j),M)));
    float z=0; for(int j=0;j<n;j++) z+=S[j]; z=1/z; v o[16]; for(int i=0;i<16;i++) o[i]=wasm_f32x4_splat(0);
    for(int j=0;j<n;j++){ v a=wasm_f32x4_splat(S[j]*z); const float*r=u+j*D+h*64; for(int i=0;i<16;i++) o[i]=wasm_f32x4_add(o[i],wasm_f32x4_mul(a,wasm_v128_load(r+i*4))); }
    for(int i=0;i<16;i++) wasm_v128_store(A+h*64+i*4,o[i]); }
  mv4(A,(uint8_t*)t[5],f(6),f(7),X,D,D,1); lnorm(X,f(1),Y); mv4(Y,(uint8_t*)t[8],f(9),f(10),G,F,D,0); gelu(G,F); mv4(G,(uint8_t*)t[11],f(12),f(13),X,D,F,1); }
EX(logits) void logits(const float*x,float*out){ lnorm(x,lnf,Y); quant(Y,D);
  for(int n=0;n<VP;n++){ const int8_t*p=wte+n*D; const int16_t*q=xq; v acc=wasm_f32x4_splat(0);
    for(int b=0;b<D/32;b++,p+=32,q+=32){ v r=wasm_v128_load(p),e=wasm_v128_load(p+16);
      v t=wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(r),wasm_v128_load(q)),wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(r),wasm_v128_load(q+8)));
      t=wasm_i32x4_add(t,wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(e),wasm_v128_load(q+16)),wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(e),wasm_v128_load(q+24))));
      acc=wasm_f32x4_add(acc,wasm_f32x4_mul(wasm_f32x4_convert_i32x4(t),wasm_v128_load32_splat(xs+b))); }
    out[n]=hs(acc)*wts[n]; } }
