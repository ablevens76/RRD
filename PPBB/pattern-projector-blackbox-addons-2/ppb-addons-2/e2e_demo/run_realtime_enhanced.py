#!/usr/bin/env python3
"""
Real-time demo (enhanced):
- Modes: GUI (matplotlib) or --headless (no plots)
- Outputs: MIDI (mido) and/or "HID" via keyboard events (pynput) as a stand-in
- Logs: optional CSV logging of detections and scores
"""
import argparse, json, math, random, time, csv
import numpy as np

def normalize(v):
    n = np.linalg.norm(v); 
    return v/n if n>0 else v

def gram_schmidt(mat):
    Q = []
    for v in mat:
        w = v.copy()
        for u in Q:
            w = w - (np.dot(w,u)/np.dot(u,u))*u
        w = normalize(w); Q.append(w)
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

def hid_press(key):
    try:
        from pynput.keyboard import Controller, Key
        kb = Controller()
        keymap = {
            "UP": Key.up, "DOWN": Key.down, "LEFT": Key.left, "RIGHT": Key.right,
            "ENTER": Key.enter, "SPACE": Key.space, "ESC": Key.esc, "A":"a","B":"b","X":"x","Y":"y"
        }
        k = keymap.get(key, key.lower()[0] if key else "z")
        kb.press(k); kb.release(k)
    except Exception as e:
        print(f"[MOCK HID] press {key} ({e})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", help="JSON with orthonormal masks")
    ap.add_argument("--receivers", type=int, default=6)
    ap.add_argument("--masks_count", type=int, default=6)
    ap.add_argument("--rate", type=float, default=300.0)
    ap.add_argument("--noise", type=float, default=0.06)
    ap.add_argument("--threshold_db", type=float, default=6.0)
    ap.add_argument("--dwell_ms", type=int, default=30)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--mode", choices=["midi","hid","both"], default="midi")
    ap.add_argument("--keymap", help="JSON map: mask index -> key label (UP, A, etc.)")
    ap.add_argument("--log_csv", help="CSV path to log detections and/or scores")
    ap.add_argument("--log_scores", action="store_true", help="Log S_i(t) rows as well")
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
    keymap = {str(i): "A" for i in range(M)}
    if args.keymap:
        try:
            keymap.update(json.load(open(args.keymap,"r")))
        except Exception as e:
            print("Bad keymap:", e)

    csv_writer = None; f = None
    if args.log_csv:
        f = open(args.log_csv, "w", newline="")
        if args.log_scores:
            csv_writer = csv.writer(f); csv_writer.writerow(["t","active","i","S"])
        else:
            csv_writer = csv.writer(f); csv_writer.writerow(["t","event","mask","value"])

    if not args.headless:
        import matplotlib.pyplot as plt
        plt.ion()
        fig = plt.figure(); ax = fig.add_subplot(111)
        ax.set_title("S_i(t)"); ax.set_xlabel("time (s)"); ax.set_ylabel("score")
        lines = [ax.plot([],[])[0] for _ in range(M)]
        ax.legend([f"S[{i}]" for i in range(M)])
        xs = [[] for _ in range(M)]; ys = [[] for _ in range(M)]
    else:
        xs=ys=None

    acc = [0]*M; t0=time.time(); next_switch=0.0; active=None; dt=1.0/args.rate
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
                if S[i] > thr: acc[i]+=1
                else: acc[i]=0
                if acc[i]>=dwell_n: hits.append(i); acc[i]=0
            tt = now - t0
            if csv_writer and args.log_scores:
                for i in range(M): csv_writer.writerow([f"{tt:.4f}", -1 if active is None else active, i, f"{S[i]:.6f}"])
            if not args.headless:
                import matplotlib.pyplot as plt
                for i in range(M):
                    xs[i].append(tt); ys[i].append(S[i]); lines[i].set_data(xs[i][-800:], ys[i][-800:])
                ax.relim(); ax.autoscale_view(); plt.pause(0.001)
            for i in hits:
                if args.mode in ("midi","both"):
                    midi_send(notes[i % len(notes)], vel=min(127,int(40+60*min(S[i],4))))
                if args.mode in ("hid","both"):
                    hid_press(keymap.get(str(i), "A"))
                if csv_writer and not args.log_scores:
                    csv_writer.writerow([f"{tt:.4f}", "hit", i, f"{S[i]:.6f}"])
            time.sleep(max(0.0, dt - (time.time()-now)))
    except KeyboardInterrupt:
        pass
    finally:
        if f: f.close()

if __name__ == "__main__":
    main()
