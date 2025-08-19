#!/usr/bin/env python3
import argparse, json, math, random, time
import numpy as np
import matplotlib.pyplot as plt

def normalize(v):
    n = np.linalg.norm(v); 
    return v/n if n>0 else v

def gram_schmidt(mat):
    Q = []
    for v in mat:
        w = v.copy()
        for u in Q:
            w = w - (np.dot(w,u)/np.dot(u,u))*u
        w = normalize(w)
        Q.append(w)
    return np.stack(Q, axis=0)

def simulate_step(masks, active_idx, noise=0.05):
    K = masks.shape[1]
    s = np.zeros(K, dtype=np.float32)
    if active_idx is not None:
        s += masks[active_idx]
    v = np.random.uniform(-1,1,size=K).astype(np.float32)
    v = normalize(v); s += 0.1*v
    s += np.random.normal(0, noise, size=K).astype(np.float32)
    return s

def midi_send(note, vel=100, dur=0.08):
    try:
        import mido, time
        out = mido.open_output()
        out.send(mido.Message("note_on", note=note, velocity=int(vel), channel=0))
        time.sleep(dur)
        out.send(mido.Message("note_off", note=note, velocity=0, channel=0))
    except Exception as e:
        print(f"[MOCK MIDI] note {note} vel={vel} dur={dur} ({e})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=False)
    ap.add_argument("--receivers", type=int, default=6)
    ap.add_argument("--masks_count", type=int, default=6)
    ap.add_argument("--rate", type=float, default=300.0)
    ap.add_argument("--noise", type=float, default=0.06)
    ap.add_argument("--threshold_db", type=float, default=6.0)
    ap.add_argument("--dwell_ms", type=int, default=30)
    args = ap.parse_args()

    if args.masks:
        obj = json.load(open(args.masks, "r"))
        P = np.array(obj["masks"], dtype=np.float32)
    else:
        rnd = [np.random.uniform(-1,1,size=args.receivers).astype(np.float32) for _ in range(args.masks_count)]
        P = gram_schmidt(rnd)
    M, K = P.shape
    dwell_n = max(1, int(args.dwell_ms * args.rate / 1000.0))
    thr = 10.0**(args.threshold_db/10.0)
    notes = [36,38,42,45,47,48,50,52,55]

    plt.ion()
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.set_title("S_i(t) real-time"); ax.set_xlabel("time (s)"); ax.set_ylabel("score")
    lines = [ax.plot([],[])[0] for _ in range(M)]
    ax.legend([f"S[{i}]" for i in range(M)])
    xs = [[] for _ in range(M)]; ys = [[] for _ in range(M)]
    acc = [0]*M; t0 = time.time(); next_switch = 0.0; active=None; dt=1.0/args.rate

    try:
        while True:
            now = time.time()
            if now >= next_switch:
                if random.random() < 0.5:
                    active = random.randrange(M); next_switch = now + random.uniform(0.3,0.8)
                else:
                    active = None; next_switch = now + random.uniform(0.2,0.6)
            s = simulate_step(P, active, noise=args.noise)
            a = np.dot(P, s); S = a*a
            hits = []
            for i in range(M):
                if S[i] > thr:
                    acc[i]+=1
                    if acc[i]>=dwell_n: hits.append(i); acc[i]=0
                else: acc[i]=0
            tt = now - t0
            for i in range(M):
                xs[i].append(tt); ys[i].append(S[i]); lines[i].set_data(xs[i][-800:], ys[i][-800:])
            ax.relim(); ax.autoscale_view(); plt.pause(0.001)
            for i in hits:
                midi_send(notes[i % len(notes)], vel=min(127,int(40+60*min(S[i],4))))
            time.sleep(max(0.0, dt - (time.time()-now)))
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
