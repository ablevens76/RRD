#!/usr/bin/env python3
import sys, json, os, subprocess, numpy as np
try:
    from PyQt5.QtWidgets import QApplication, QWidget, QFileDialog, QVBoxLayout, QPushButton, QTextEdit, QLabel, QHBoxLayout, QSpinBox
except Exception:
    from PySide6.QtWidgets import QApplication, QWidget, QFileDialog, QVBoxLayout, QPushButton, QTextEdit, QLabel, QHBoxLayout, QSpinBox
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

def normalize(v): import numpy as np; n=np.linalg.norm(v); return v/n if n>0 else v
def gram_schmidt(vectors):
    import numpy as np
    out=[]
    for v in vectors:
        w=v.copy()
        for u in out: w = w - (np.dot(w,u)/np.dot(u,u))*u
        out.append(normalize(w))
    import numpy as np
    return np.stack(out, axis=0)
def cross(P):
    import numpy as np
    M=P.shape[0]; C=np.zeros((M,M))
    for i in range(M):
        for j in range(M): C[i,j]=float(np.dot(P[i],P[j]))
    return C

class Studio(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mask Studio — Signed")
        self.profile_path=None; self.profile=None; self.masks=None
        self.k=QSpinBox(); self.k.setRange(2,64); self.k.setValue(6)
        self.m=QSpinBox(); self.m.setRange(2,64); self.m.setValue(6)
        self.log=QTextEdit(); self.log.setReadOnly(True)
        self.fig=Figure(figsize=(5,4)); self.canvas=FigureCanvas(self.fig)
        top=QVBoxLayout(self); row=QHBoxLayout()
        bOpen=QPushButton("Open Profile"); bGen=QPushButton("Generate Masks")
        bSave=QPushButton("Save masks.json"); bPNG=QPushButton("Export PNG")
        bSign=QPushButton("Sign Profile"); bVerify=QPushButton("Verify Signature")
        for w in (bOpen, QLabel("K"), self.k, QLabel("M"), self.m, bGen, bSave, bPNG, bSign, bVerify):
            row.addWidget(w)
        top.addLayout(row); top.addWidget(self.canvas); top.addWidget(self.log)
        bOpen.clicked.connect(self.open_profile); bGen.clicked.connect(self.gen)
        bSave.clicked.connect(self.save); bPNG.clicked.connect(self.png)
        bSign.clicked.connect(self.sign_profile); bVerify.clicked.connect(self.verify_profile)

    def open_profile(self):
        p,_=QFileDialog.getOpenFileName(self,"Open Profile","","JSON (*.json)")
        if not p: return
        self.profile_path=p; self.profile=json.load(open(p,"r"))
        self.log.append(f"Loaded {self.profile.get('name','?')}")

    def gen(self):
        import numpy as np
        K=self.k.value(); M=self.m.value()
        rnd=[normalize(np.random.uniform(-1,1,size=K)) for _ in range(M)]
        P=gram_schmidt(rnd); self.masks=P; C=cross(P)
        ax=self.fig.clear() or self.fig.add_subplot(111)
        im=ax.imshow(C, vmin=-1, vmax=1); ax.set_title("Mask Cross-Correlation"); self.canvas.draw()
        off=(np.abs(C - np.eye(M))).max(); self.log.append(f"Generated {M}×{K}; max |offdiag|={off:.3f}")

    def save(self):
        if self.masks is None: self.log.append("No masks"); return
        p,_=QFileDialog.getSaveFileName(self,"Save masks","","JSON (*.json)")
        if not p: return
        obj={"K":int(self.masks.shape[1]),"M":int(self.masks.shape[0]),"masks":self.masks.tolist(),"profile": self.profile.get('name') if self.profile else None}
        json.dump(obj, open(p,"w"), indent=2); self.log.append(f"Saved {p}")

    def png(self):
        p,_=QFileDialog.getSaveFileName(self,"Export PNG","","PNG (*.png)")
        if not p: return
        self.fig.savefig(p,dpi=140); self.log.append(f"Exported {p}")

    def sign_profile(self):
        if not self.profile_path: self.log.append("Open a profile first."); return
        sig,_=QFileDialog.getSaveFileName(self,"Save Signature","","SIG (*.sig)")
        if not sig: return
        key,_=QFileDialog.getOpenFileName(self,"Select key","", "All Files (*)")
        if not key: return
        cmd=[sys.executable, os.path.join(os.path.dirname(__file__), "..","..","tools","sign_profile.py"), self.profile_path, sig, open(key,"r").read().strip()]
        try: subprocess.check_call(cmd); self.log.append(f"Signed → {sig}")
        except Exception as e: self.log.append(f"Sign failed: {e}")

    def verify_profile(self):
        if not self.profile_path: self.log.append("Open a profile first."); return
        sig,_=QFileDialog.getOpenFileName(self,"Open Signature","","SIG (*.sig)")
        if not sig: return
        key,_=QFileDialog.getOpenFileName(self,"Verify key","", "All Files (*)")
        if not key: return
        cmd=[sys.executable, os.path.join(os.path.dirname(__file__), "..","..","tools","verify_profile.py"), self.profile_path, sig, open(key,"r").read().strip()]
        try: out=subprocess.check_output(cmd, text=True).strip(); self.log.append(f"Verify: {out}")
        except Exception as e: self.log.append(f"Verify failed: {e}")

if __name__=="__main__":
    app=QApplication(sys.argv); w=Studio(); w.resize(1000,720); w.show(); sys.exit(app.exec_())
