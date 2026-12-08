"""Generate a calm instrumental background track locally (no account or credits needed).
usage: python tools/make_music.py out.wav [seconds=160] [bpm=84] [key_semitones=0] [seed=1]"""
import sys, wave
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt

out = sys.argv[1]
dur = float(sys.argv[2]) if len(sys.argv) > 2 else 160
bpm = float(sys.argv[3]) if len(sys.argv) > 3 else 84
key = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
SR = 44100
N = int(dur * SR)
beat = 60 / bpm
bar = beat * 4
L, R = np.zeros(N + SR * 6), np.zeros(N + SR * 6)

def hz(m): return 440 * 2 ** ((m + key - 69) / 12)

def add(buf, sig, t0, gain=1.0):
    i = int(t0 * SR)
    if i >= len(buf): return
    sig = sig[: len(buf) - i]
    buf[i:i + len(sig)] += sig * gain

def pad(m, length):
    t = np.arange(int(length * SR)) / SR
    f = hz(m); s = np.zeros_like(t)
    for d in (-0.004, 0, 0.004):
        for h, a in ((1, 1), (2, .35), (3, .18), (4, .07)):
            s += a * np.sin(2 * np.pi * f * (1 + d) * h * t + rng.uniform(0, 6.28))
    env = np.minimum(1, t / 1.6) * np.minimum(1, (length - t) / 1.8)
    return s * env * (1 + 0.08 * np.sin(2 * np.pi * 0.21 * t))

def pluck(m, length=1.4, bright=0.25):
    t = np.arange(int(length * SR)) / SR
    f = hz(m)
    s = np.sin(2 * np.pi * f * t) + bright * np.sin(2 * np.pi * f * 4 * t) * np.exp(-t * 9) + 0.12 * np.sin(2 * np.pi * f * 2 * t)
    return s * np.exp(-t * 4.2) * np.minimum(1, t / 0.004)

def bell(m, length=3.0):
    t = np.arange(int(length * SR)) / SR
    f = hz(m)
    return (np.sin(2 * np.pi * f * t) + .4 * np.sin(2 * np.pi * f * 2.01 * t) * np.exp(-t * 3)) * np.exp(-t * 1.6) * np.minimum(1, t / .003)

# I - vi - IV - V with gentle extensions (roots as MIDI notes around C3)
prog = [(48, [60, 64, 67, 71]), (45, [57, 60, 64, 67]), (41, [57, 60, 65, 69]), (43, [59, 62, 67, 69])]
chord_len = bar * 2
t, k = 0.0, 0
intro = 9.0
while t < dur:
    root, notes = prog[k % 4]
    sec = t / dur
    for n in notes:
        p = pad(n, chord_len + 2.0)
        add(L, p, t, 0.050); add(R, np.roll(p, 300), t, 0.050)
    b = pad(root - 12, chord_len + 1.0)
    add(L, b, t, 0.085); add(R, b, t, 0.085)
    if t >= intro - 0.01:
        steps = int(round(chord_len / (beat / 2)))
        pat = [0, 2, 1, 3, 2, 1, 3, 2] if (k // 4) % 2 == 0 else [0, 1, 2, 3, 1, 2, 3, 1]
        for s in range(steps):
            if s % 8 in (3,) and rng.random() < 0.5: continue
            n = notes[pat[s % 8]] + 12
            g = 0.16 * (0.75 + 0.25 * (s % 2 == 0)) * (0.8 + 0.2 * rng.random())
            pl = pluck(n)
            pan = 0.35 + 0.3 * (s % 2)
            add(L, pl, t + s * beat / 2, g * (1 - pan)); add(R, pl, t + s * beat / 2, g * pan)
            # dotted-eighth echo on the opposite side
            add(R, pl, t + s * beat / 2 + beat * 0.75, g * 0.28 * (1 - pan)); add(L, pl, t + s * beat / 2 + beat * 0.75, g * 0.28 * pan)
        if sec > 0.3:  # slow melody bells on top
            for j, off in enumerate((0, 4)):
                n = notes[(k + j * 2) % 4] + 24
                bl = bell(n)
                add(L, bl, t + off * beat, 0.07); add(R, bl, t + off * beat + 0.012, 0.07)
        if sec > 0.62:  # lift in the final third: octave doubling
            for s in range(0, steps, 2):
                pl = pluck(notes[pat[(s + 2) % 8]] + 24, 1.0, 0.1)
                add(L, pl, t + s * beat / 2 + beat / 4, 0.045); add(R, pl, t + s * beat / 2 + beat / 4, 0.055)
        # soft heartbeat pulse
        for bi in range(int(round(chord_len / beat))):
            tt = np.arange(int(0.22 * SR)) / SR
            th = np.sin(2 * np.pi * (58 * tt + 40 * (1 - np.exp(-tt * 30)) / 30)) * np.exp(-tt * 22)
            g = 0.16 if bi % 2 == 0 else 0.07
            add(L, th, t + bi * beat, g); add(R, th, t + bi * beat, g)
    t += chord_len; k += 1

# reverb
ir_t = np.arange(int(2.8 * SR)) / SR
def ir(): return rng.standard_normal(len(ir_t)) * np.exp(-ir_t * 2.4) * np.minimum(1, ir_t / 0.01)
sos = butter(2, [180, 5200], btype="band", fs=SR, output="sos")
wl = sosfilt(sos, fftconvolve(L, ir())[: len(L)]); wr = sosfilt(sos, fftconvolve(R, ir())[: len(R)])
wl /= np.abs(wl).max() + 1e-9; wr /= np.abs(wr).max() + 1e-9
mix = np.stack([L / (np.abs(L).max() + 1e-9) * 0.8 + wl * 0.33, R / (np.abs(R).max() + 1e-9) * 0.8 + wr * 0.33], axis=1)[:N]
lp = butter(2, 9000, fs=SR, output="sos"); mix = sosfilt(lp, mix, axis=0)
tt = np.arange(N) / SR
mix *= (np.minimum(1, tt / 2.0) * np.minimum(1, (dur - tt) / 5.0))[:, None]
mix = np.tanh(mix / np.abs(mix).max() * 1.15) * 0.82
with wave.open(out, "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())
print("wrote", out, f"{dur:.0f}s {bpm:.0f}bpm")
