#!/usr/bin/env python3
import argparse, math
import matplotlib.pyplot as plt
P0=20e-6
def est_p(N,Vpp,R): return 0.1 * N * Vpp / max(0.05,R)
def spl_db(p): return 20.0*math.log10(max(1e-9,p)/P0)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--N",type=int,default=16); ap.add_argument("--Vpp",type=float,default=20.0)
    ap.add_argument("--R",type=float,default=0.15); ap.add_argument("--out_plot",default="spl_plot.png")
    args=ap.parse_args()
    L=spl_db(est_p(args.N,args.Vpp,args.R)); print(f"Est SPL ≈ {L:.1f} dB re 20 µPa (rough)")
    xs=[i/100.0 for i in range(5,101,5)]
    ys=[L + 10*math.log10(d if d>0 else 1e-6) for d in xs]
    plt.figure(); plt.title("Estimated SPL vs Duty Cycle (rough)"); plt.xlabel("duty"); plt.ylabel("SPL (dB re 20 µPa)"); plt.plot(xs,ys); plt.tight_layout(); plt.savefig(args.out_plot,dpi=140); print("Wrote",args.out_plot)
if __name__=="__main__": main()
