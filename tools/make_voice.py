"""Speak each line of videos/<slug>/script.json into voice/NN.mp3 with the local Kokoro model (free, offline).
usage: python tools/make_voice.py videos/<slug> [voice=am_michael] [speed=0.95]
Any other voice source works too: just drop files named 01.mp3, 02.mp3 ... into the voice folder."""
import sys, json, subprocess
from pathlib import Path
import soundfile as sf
from kokoro_onnx import Kokoro

root = Path(__file__).resolve().parent.parent
vdir = Path(sys.argv[1])
voice = sys.argv[2] if len(sys.argv) > 2 else "am_michael"
speed = float(sys.argv[3]) if len(sys.argv) > 3 else 0.95
k = Kokoro(str(root / "assets/models/kokoro-v1.0.onnx"), str(root / "assets/models/voices-v1.0.bin"))
(vdir / "voice").mkdir(exist_ok=True)
for n, line in enumerate(json.loads((vdir / "script.json").read_text(encoding="utf-8")), 1):
    samples, sr = k.create(line.get("say", line["text"]), voice=voice, speed=speed, lang="en-us")
    wav = vdir / "voice" / f"{n:02d}.wav"
    sf.write(wav, samples, sr)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-af",
                    "silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,highpass=f=70,loudnorm=I=-17:TP=-1.5",
                    "-ar", "48000", "-b:a", "192k", str(wav.with_suffix(".mp3"))], check=True)
    wav.unlink()
    print(f"{n:02d}", line["text"])
