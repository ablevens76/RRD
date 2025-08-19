#!/usr/bin/env python3
import numpy as np, subprocess, tempfile, os
def normalize(v): n=np.linalg.norm(v); return v/n if n>0 else v
def gs(rnd):
    out=[]
    for v in rnd:
        w=v.copy()
        for u in out: w = w - (np.dot(w,u)/np.dot(u,u))*u
        out.append(normalize(w))
    return np.stack(out,axis=0)
K,M=6,6
rng=np.random.default_rng(42)
rnd=[rng.uniform(-1,1,size=K).astype(np.float32) for _ in range(M)]
P=gs(rnd).astype(np.float32)
s=normalize(rng.uniform(-1,1,size=K).astype(np.float32))
py = (P @ s)**2
c_code=f'''
#include <stdio.h>
double dot(const float *a,const float *b,int n){{ double s=0; for(int i=0;i<n;i++) s+=a[i]*b[i]; return s; }}
int main(){{
  const int K={K}, M={M};
  float P[{M*K}]={{ {",".join(f"{x:.8f}" for x in P.flatten())} }};
  float s[{K}]={{ {",".join(f"{x:.8f}" for x in s)} }};
  for(int i=0;i<M;i++){{ double d=dot(&P[i*K], s, K); printf("%.6f\n", d*d); }}
  return 0;
}}'''
with tempfile.TemporaryDirectory() as td:
    cp=os.path.join(td,"p.c"); open(cp,"w").write(c_code)
    exe=os.path.join(td,"p"); subprocess.check_call(["gcc","-O2","-std=c99",cp,"-o",exe])
    out=subprocess.check_output([exe], text=True).strip().splitlines()
c=np.array([float(x) for x in out], dtype=np.float32)
diff=np.max(np.abs(py-c)); print("Max abs diff:", float(diff)); assert diff<1e-4
