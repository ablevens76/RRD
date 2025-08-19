#!/usr/bin/env python3
import argparse, csv, os, io, base64
import matplotlib.pyplot as plt

def load_csv(path):
    rows=[]; 
    with open(path,"r") as f:
        rd=csv.DictReader(f)
        for r in rd: rows.append({"t":float(r["t"]), "active":int(r["active"]), "i":int(r["i"]), "S":float(r["S"])})
    return rows

def compute_auc(pos, neg, thresholds):
    roc=[]
    for T in thresholds:
        tp=sum(1 for s in pos if s>=T); fn=sum(1 for s in pos if s<T)
        fp=sum(1 for s in neg if s>=T); tn=sum(1 for s in neg if s<T)
        tpr= tp/(tp+fn) if (tp+fn)>0 else 0.0
        fpr= fp/(fp+tn) if (fp+tn)>0 else 0.0
        roc.append((fpr,tpr))
    roc.sort(); auc=0.0
    for (x1,y1),(x2,y2) in zip(roc[:-1], roc[1:]): auc += (x2-x1)*(y1+y2)/2.0
    return auc

def fig_b64(fig):
    buf=io.BytesIO(); fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True); ap.add_argument("--masks", type=int, default=None)
    a=ap.parse_args()
    rows=load_csv(a.csv); M=a.masks if a.masks else 1+max(r["i"] for r in rows)
    entries=[]
    for i in range(M):
        xs=[r["t"] for r in rows if r["i"]==i]; ys=[r["S"] for r in rows if r["i"]==i]
        fig=plt.figure(); ax=fig.add_subplot(111); ax.set_title(f"S[{i}](t)"); ax.set_xlabel("t (s)"); ax.set_ylabel("Score"); ax.plot(xs,ys)
        b64=fig_b64(fig); plt.close(fig)
        pos=[r["S"] for r in rows if r["i"]==i and r["active"]==i]
        neg=[r["S"] for r in rows if r["i"]==i and r["active"]!=i]
        thr=sorted(set(pos+neg)) if (pos and neg) else [0.0,1.0]
        auc=compute_auc(pos,neg,thr) if (pos and neg) else float("nan")
        entries.append((i,auc,b64,len(pos),len(neg)))
    html=["<html><head><meta charset='utf-8'><title>PPB Report</title></head><body><h1>Bench Report</h1><table border='1' cellpadding='6' cellspacing='0'><tr><th>Mask</th><th>AUC</th><th>Pos</th><th>Neg</th><th>Plot</th></tr>"]
    for (i,auc,b64,npos,nneg) in entries:
        aucs="n/a" if (auc!=auc) else f"{auc:.3f}"
        html.append(f"<tr><td>{i}</td><td>{aucs}</td><td>{npos}</td><td>{nneg}</td><td><img src='data:image/png;base64,{b64}'/></td></tr>")
    html.append("</table></body></html>")
    open(a.out,"w").write("\n".join(html)); print("Wrote", a.out)
if __name__=="__main__": main()
