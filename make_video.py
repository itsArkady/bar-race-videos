"""Bar-chart-race video generator (1080x1350, 24 fps).

    python make_video.py plan   videos/<slug>/config.json   -> writes script.json (narration lines + timings)
    python make_video.py still  videos/<slug>/config.json 2008.5  -> one preview frame (preview.png)
    python make_video.py render videos/<slug>/config.json   -> final.mp4 (uses voice/NN.mp3 and music.mp3 if present)

Data is a wide CSV: name,code,<year>,<year>,...  (code = ISO-2 flag code; optional 'color' column)
"""
import csv, json, math, subprocess, sys, hashlib, urllib.request
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parent
W, H, FPS, SS = 1080, 1350, 24, 2
BG = (243, 236, 219)
FONT_TITLE = ROOT / "assets/fonts/DejaVuSans-Bold.ttf"
# Arial on Windows; the bundled metric-compatible Liberation Sans everywhere else (e.g. cloud/Linux)
FONT_BOLD = "C:/Windows/Fonts/arialbd.ttf" if Path("C:/Windows/Fonts/arialbd.ttf").exists() else ROOT / "assets/fonts/LiberationSans-Bold.ttf"
FONT_REG = "C:/Windows/Fonts/arial.ttf" if Path("C:/Windows/Fonts/arial.ttf").exists() else ROOT / "assets/fonts/LiberationSans-Regular.ttf"

ROW_Y0, ROW_PITCH, BAR_H = 172, 66, 45
BAR_X0, BAR_MAX = 85, 630
FLAG_R = 25

COLORS = {
    "gb": "#1B2F80", "cn": "#D01C24", "in": "#F07012", "ph": "#6CBDDD", "us": "#2850A8", "it": "#74C850",
    "hk": "#C02450", "de": "#606060", "vn": "#009C84", "pl": "#8C64A0", "pk": "#007838", "pt": "#C82880",
    "jm": "#1E1E1E", "lk": "#D08C00", "kr": "#3470B8", "ir": "#B01858", "nl": "#E87828", "gr": "#2858A8",
    "gy": "#1E9640", "hu": "#2E8B57", "fr": "#3860B8", "sy": "#C86428", "nz": "#111111", "ie": "#169B62",
    "tr": "#E30A17", "ru": "#3D5A9E", "ua": "#F2C200", "ro": "#7A4FA3", "mx": "#0B7A4B", "br": "#1FA34A",
    "jp": "#BC002D", "es": "#C9A000", "za": "#007A4D", "my": "#1A3C8C", "id": "#D4442C", "th": "#2D2A7A",
    "np": "#B5123A", "bd": "#00684A", "lb": "#D0453A", "eg": "#8A6A2F", "ng": "#008751", "iq": "#7A1F1F",
    "af": "#3A3A3A", "kz": "#00A3BF", "rs": "#8C3A52", "hr": "#3F6FC2", "ba": "#33479E", "mk": "#D2691E",
    "tw": "#2A4DAF", "sg": "#D9475A", "fj": "#62B5E5", "cl": "#B02A30", "co": "#D9A400", "pe": "#C0392B",
}
PALETTE = ["#4E79A7", "#F28E2B", "#59A14F", "#B07AA1", "#E15759", "#499894", "#9C755F", "#D37295",
           "#86BCB6", "#B6992D", "#5F6B8A", "#A0522D", "#2F8F9D", "#8E6C8A", "#6B8E23", "#C0504D"]


def hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def font(path, size):
    return ImageFont.truetype(str(path), int(round(size * SS)))


# ---------------------------------------------------------------- data / timeline
def load(cfg_path):
    cfg_path = Path(cfg_path).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["_dir"] = cfg_path.parent
    with open(ROOT / cfg["data"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    years = [int(c) for c in rows[0] if c.isdigit()]
    ents = []
    for r in rows:
        vals = [float(r[str(y)] or 0) for y in years]
        code = r["code"].lower()
        color = r.get("color") or cfg.get("colors", {}).get(code) or COLORS.get(code) or \
            PALETTE[int(hashlib.md5(code.encode()).hexdigest(), 16) % len(PALETTE)]
        ents.append({"name": r["name"], "code": code, "vals": vals, "color": color})
    cfg["_years"] = years
    cfg.setdefault("rows", 16)
    cfg.setdefault("seconds_per_year", 4.46)
    cfg.setdefault("outro_hold", 2.9)
    cfg.setdefault("unit", "people")
    cfg.setdefault("subtitle", f"{years[0]}\u2013{years[-1]}")
    return cfg, ents


def timeline(cfg, ents, total=None):
    years = cfg["_years"]
    y0, y1 = years[0], years[-1]
    race = (y1 - y0) * cfg["seconds_per_year"]
    total = total or race + cfg["outro_hold"]
    F = int(math.ceil(total * FPS))
    t = np.arange(F) / FPS
    yr = y0 + (y1 - y0) * np.clip(t / race, 0, 1)
    vals = np.stack([np.interp(yr, years, e["vals"]) for e in ents], axis=1)  # F x N
    order = np.argsort(-vals, axis=1, kind="stable")
    rank = np.empty_like(order)
    rank[np.arange(F)[:, None], order] = np.arange(len(ents))[None, :]
    keep = np.where(rank.min(axis=0) < cfg["rows"] + 2)[0]
    vals, rank = vals[:, keep], rank[:, keep].astype(float)
    ents = [ents[i] for i in keep]
    pos = np.empty_like(rank)
    k = 1 - math.exp(-(1 / FPS) / 0.22)
    p = rank[0].copy()
    for i in range(F):
        p += (rank[i] - p) * k
        pos[i] = p
    return {"yr": yr, "vals": vals, "rank": rank, "pos": pos, "race": race, "total": F / FPS}, ents


def approx(n):
    """Spoken approximation: 1,015,630 -> 'just over one million'; 179,851 -> 'almost 180,000'."""
    mag = 10 ** (len(str(int(n))) - 2)
    r = round(n / mag) * mag
    lead = "almost" if r > n else "just over" if r < n else "exactly"
    if r >= 1_000_000:
        m = r / 1_000_000
        words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
        txt = f"{words.get(m, f'{m:g}')} million" if m == int(m) else f"{m:g} million"
    else:
        txt = f"{int(r):,}"
    return f"{lead} {txt}"


SPOKEN = {"USA": "the United States", "United Kingdom": "the United Kingdom", "Philippines": "the Philippines",
          "Netherlands": "the Netherlands", "UAE": "the United Arab Emirates", "DR Congo": "the D.R. Congo"}


def say(name):
    return SPOKEN.get(name, name)


def cap(s):
    return s[:1].upper() + s[1:]


def plan(cfg, ents):
    tl, ents = timeline(cfg, ents)
    y0, y1 = cfg["_years"][0], cfg["_years"][-1]
    lead = np.argmin(tl["rank"], axis=1)
    changes, i = [], 1
    F = len(lead)
    while i < F:
        if lead[i] != lead[i - 1]:
            j = i
            while j < F and lead[j] == lead[i]:
                j += 1
            held = tl["yr"][min(j, F - 1)] - tl["yr"][i]
            if held >= 1.0 or j >= F:
                year = int(math.ceil(tl["yr"][i]))
                at = (year - y0) * cfg["seconds_per_year"]
                changes.append((min(at, tl["race"] - 12), year, say(ents[lead[i]]["name"])))
            i = j
        else:
            i += 1
    n = cfg.get("narration", {})
    first = say(ents[lead[0]]["name"])
    lines = [{"at": 0.2, "text": n.get("intro", "{title}, {y0} to {y1}.").format(title=cfg["title"], y0=y0, y1=y1)}]
    hook = n.get("hook_change", "{first} led at first, but not for long.") if changes else \
        n.get("hook_steady", "{first} leads from the very first year. Can anyone catch up?")
    lines.append({"at": 0.2, "text": hook.format(first=cap(first))})
    for c, (t, year, name) in enumerate(changes):
        txt = cap(n.get("change", "{name} takes the lead in {year}").format(name=name, year=year))
        txt += n.get("change_last", ", and never gives it back.") if c == len(changes) - 1 else "."
        lines.append({"at": round(t + 0.3, 2), "text": txt})
    fin = np.argsort(tl["rank"][-1])
    a, b = ents[fin[0]], ents[fin[1]]
    va, vb = tl["vals"][-1, fin[0]], tl["vals"][-1, fin[1]]
    f = dict(y1=y1, leader=say(a["name"]), second=say(b["name"]), value=approx(va), gap=approx(va - vb),
             unit=cfg["unit"], place=cfg.get("place", ""))
    lines.append({"at": round(tl["race"] - 6.5, 2),
                  "text": n.get("outro", "In {y1}, {value} {unit} born in {leader} live in {place}.").format(**f)})
    lines.append({"at": round(tl["race"], 2),
                  "text": cap(n.get("outro2", "{gap} more than {second} in second place.").format(**f))})
    return lines


# ---------------------------------------------------------------- drawing
_flag_cache = {}


def flag_png(code):
    p = ROOT / "assets/flags" / f"{code}.png"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(f"https://flagcdn.com/w320/{code}.png", headers={"User-Agent": "Mozilla/5.0"})
        p.write_bytes(urllib.request.urlopen(req, timeout=30).read())
    return Image.open(p).convert("RGB")


def flag_disc(code):
    if code not in _flag_cache:
        d = (FLAG_R + 3) * 2 * SS
        im = Image.new("RGBA", (d, d), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        dr.ellipse((0, 0, d - 1, d - 1), fill=(0, 0, 0, 45))
        dr.ellipse((SS, SS, d - 1 - SS, d - 1 - SS), fill=(255, 255, 255, 255))
        fd = (FLAG_R - 1) * 2 * SS
        try:
            fl = flag_png(code)
            s = fl.height
            fl = fl.crop(((fl.width - s) // 2, 0, (fl.width + s) // 2, s)).resize((fd, fd), Image.LANCZOS)
        except Exception:
            fl = Image.new("RGB", (fd, fd), (150, 150, 150))
        m = Image.new("L", (fd * 2, fd * 2), 0)
        ImageDraw.Draw(m).ellipse((0, 0, fd * 2 - 1, fd * 2 - 1), fill=255)
        im.paste(fl, ((d - fd) // 2, (d - fd) // 2), m.resize((fd, fd), Image.LANCZOS))
        _flag_cache[code] = im
    return _flag_cache[code]


def static_layer(cfg):
    im = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(im)
    size = 40
    ft = font(FONT_TITLE, size)
    flag_w = 58 if cfg.get("title_flag") else 0
    while d.textlength(cfg["title"], font=ft) / SS > W - 80 - flag_w and size > 24:
        size -= 1
        ft = font(FONT_TITLE, size)
    d.text((40 * SS, 63 * SS), cfg["title"], font=ft, fill=(32, 32, 32), anchor="lm")
    if cfg.get("title_flag"):
        x = 40 * SS + d.textlength(cfg["title"], font=ft) + 10 * SS
        fl = flag_png(cfg["title_flag"])
        fh = 44 * SS
        fl = fl.resize((int(fl.width * fh / fl.height), fh), Image.LANCZOS).convert("RGBA")
        fl = fl.crop(((fl.width - 46 * SS) // 2, 0, (fl.width + 46 * SS) // 2, fh))
        m = Image.new("L", fl.size, 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, fl.width - 1, fl.height - 1), 5 * SS, fill=255)
        im.paste(fl, (int(x), 41 * SS), m)
    d.text((40 * SS, 111 * SS), cfg["subtitle"], font=font(FONT_REG, 24), fill=(110, 106, 98), anchor="lm")
    # hero object + ground shadow
    hero = cfg.get("hero")
    if hero and (cfg["_dir"] / hero).exists():
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).ellipse((725 * SS, 1100 * SS, 1025 * SS, 1132 * SS), fill=(60, 50, 40, 150))
        sh = sh.filter(ImageFilter.GaussianBlur(9 * SS))
        im.paste(sh, (0, 0), sh)
        h = Image.open(cfg["_dir"] / hero).convert("RGBA")
        h = h.crop(h.getbbox())
        box = (345 * SS, 225 * SS)
        s = min(box[0] / h.width, box[1] / h.height)
        h = h.resize((int(h.width * s), int(h.height * s)), Image.LANCZOS)
        im.paste(h, (1042 * SS - h.width, 1112 * SS - h.height), h)
    # footer
    ch = cfg.get("channel", {})
    x = 40
    if ch.get("logo") and (cfg["_dir"] / ch["logo"]).exists():
        lg = Image.open(cfg["_dir"] / ch["logo"]).convert("RGB").resize((44 * SS, 44 * SS), Image.LANCZOS)
        m = Image.new("L", lg.size, 0)
        ImageDraw.Draw(m).ellipse((0, 0, lg.width - 1, lg.height - 1), fill=255)
        im.paste(lg, (40 * SS, 1291 * SS), m)
        x = 96
    if ch.get("name"):
        d.text((x * SS, 1306 * SS), ch["name"], font=font(FONT_BOLD, 20), fill=(32, 32, 32), anchor="lm")
    if ch.get("handle"):
        d.text((x * SS, 1330 * SS), ch["handle"], font=font(FONT_REG, 16), fill=(110, 106, 98), anchor="lm")
    if cfg.get("credit"):
        d.text((1040 * SS, 1301 * SS), cfg["credit"], font=font(FONT_REG, 15), fill=(160, 155, 145), anchor="rm")
    if cfg.get("source"):
        d.text((1040 * SS, 1327 * SS), cfg["source"], font=font(FONT_REG, 19), fill=(95, 92, 86), anchor="rm")
    return im


def draw_medal(d, cx, cy, color):
    r = 9 * SS
    d.polygon([(cx - 8 * SS, cy - 15 * SS), (cx - 2 * SS, cy - 15 * SS), (cx + 3 * SS, cy - 3 * SS), (cx - 3 * SS, cy - 3 * SS)], fill=(52, 110, 200))
    d.polygon([(cx + 8 * SS, cy - 15 * SS), (cx + 2 * SS, cy - 15 * SS), (cx - 3 * SS, cy - 3 * SS), (cx + 3 * SS, cy - 3 * SS)], fill=(210, 60, 60))
    d.ellipse((cx - r, cy - r + 4 * SS, cx + r, cy + r + 4 * SS), fill=color, outline=tuple(int(c * .75) for c in color), width=SS)


G = {}


def init(cfg_path, state_path, total):
    cfg, ents = load(cfg_path)
    tl, ents = timeline(cfg, ents, total)
    G.update(cfg=cfg, ents=ents, tl=tl, static=static_layer(cfg),
             f_name=font(FONT_BOLD, 26), f_val=font(FONT_BOLD, 24), f_out=font(FONT_BOLD, 24),
             f_rank=font(FONT_BOLD, 24), f_year=font(FONT_TITLE, 100))
    for e in ents:
        e["rgb"] = hex2rgb(e["color"])
        e["name_w"] = G["f_name"].getlength(e["name"]) / SS
        flag_disc(e["code"])


def draw_row(d, im, e, v, vmax, y, unit):
    cy = y * SS
    x1 = BAR_X0 + BAR_MAX * v / vmax
    h = BAR_H * SS
    d.rounded_rectangle((BAR_X0 * SS, cy - h / 2, max(x1, BAR_X0 + BAR_H) * SS, cy + h / 2), h / 2, fill=e["rgb"])
    fits = e["name_w"] + 14 + 8 <= (x1 - FLAG_R) - BAR_X0
    if fits:
        d.text(((BAR_X0 + 14) * SS, cy), e["name"], font=G["f_name"], fill=(255, 255, 255), anchor="lm")
    fx = max(x1, BAR_X0 + BAR_H * 0.6)
    disc = flag_disc(e["code"])
    im.paste(disc, (int(fx * SS - disc.width / 2), int(cy - disc.height / 2)), disc)
    txt = f"{int(round(v)):,} {unit}".strip()
    tx = (fx + FLAG_R + 9) * SS
    d.text((tx, cy), txt, font=G["f_val"], fill=(51, 51, 51), anchor="lm")
    if not fits:
        d.text((tx + d.textlength(txt, font=G["f_val"]) + 10 * SS, cy), e["name"], font=G["f_out"], fill=(70, 68, 64), anchor="lm")


def frame(i):
    cfg, ents, tl = G["cfg"], G["ents"], G["tl"]
    n = cfg["rows"]
    im = G["static"].copy()
    d = ImageDraw.Draw(im)
    vals, pos = tl["vals"][i], tl["pos"][i]
    vmax = vals.max()
    t = i / FPS
    done = t >= tl["race"] + 0.4
    final_rank = tl["rank"][-1]
    for r in range(n):
        y = ROW_Y0 + ROW_PITCH * r
        if done and r < 3:
            draw_medal(d, 40 * SS, (y - 2) * SS, [(242, 182, 0), (184, 188, 196), (201, 122, 58)][r])
        else:
            d.text((40 * SS, y * SS), str(r + 1), font=G["f_rank"], fill=(125, 120, 112), anchor="mm")
    for j in np.argsort(-pos):  # lowest rows first so risers draw on top
        p = pos[j]
        if p > n - 0.35:
            continue
        a = min(1.0, (n - 0.35 - p) / 0.5)
        y = ROW_Y0 + ROW_PITCH * p
        if a >= 1:
            draw_row(d, im, ents[j], vals[j], vmax, y, cfg["unit"])
        else:
            base = im.copy()
            draw_row(d, im, ents[j], vals[j], vmax, y, cfg["unit"])
            im = Image.blend(base, im, a)
            d = ImageDraw.Draw(im)
    years = cfg["_years"]
    d.text((1036 * SS, 1215 * SS), str(int(tl["yr"][i] + 0.02)), font=G["f_year"], fill=(43, 43, 43), anchor="rs")
    prog = (tl["yr"][i] - years[0]) / (years[-1] - years[0])
    d.line((762 * SS, 1232 * SS, 1036 * SS, 1232 * SS), fill=(205, 198, 184), width=3 * SS)
    if prog > 0:
        d.line((762 * SS, 1232 * SS, (762 + 274 * prog) * SS, 1232 * SS), fill=(43, 43, 43), width=4 * SS)
    return im.resize((W, H), Image.LANCZOS)


def frame_bytes(i):
    return frame(i).tobytes()


# ---------------------------------------------------------------- audio / render
def dur(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True).stdout.strip()
    return float(out)


def render(cfg_path):
    cfg, ents = load(cfg_path)
    vdir = cfg["_dir"]
    script = json.loads((vdir / "script.json").read_text(encoding="utf-8")) if (vdir / "script.json").exists() else []
    clips, end = [], 0.0
    for n, line in enumerate(script, 1):
        p = vdir / "voice" / f"{n:02d}.mp3"
        if not p.exists():
            continue
        at = max(float(line["at"]), end + 0.35 if clips else 0.0)
        end = at + dur(p)
        clips.append((p, at))
    base = (cfg["_years"][-1] - cfg["_years"][0]) * cfg["seconds_per_year"] + cfg["outro_hold"]
    total = max(base, end + 1.2)
    F = int(math.ceil(total * FPS))
    total = F / FPS
    silent = vdir / "_video.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                           "-pix_fmt", "yuv420p", str(silent)], stdin=subprocess.PIPE)
    with Pool(initializer=init, initargs=(str(cfg_path), None, total)) as pool:
        for k, b in enumerate(pool.imap(frame_bytes, range(F), chunksize=8)):
            ff.stdin.write(b)
            if k % 480 == 0:
                print(f"  frame {k}/{F}", flush=True)
    ff.stdin.close()
    ff.wait()
    out = vdir / "final.mp4"
    music = vdir / "music.mp3"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(silent)]
    fc, mix = [], []
    idx = 1
    if clips:
        for p, at in clips:
            cmd += ["-i", str(p)]
            fc.append(f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,adelay={int(at * 1000)}:all=1[v{idx}]")
            idx += 1
        fc.append("".join(f"[v{k}]" for k in range(1, idx)) + f"amix=inputs={idx - 1}:normalize=0:duration=longest,"
                  f"apad=whole_dur={total},volume={cfg.get('voice_gain', 1.6)},asplit=2[vo][sc]")
    if music.exists():
        cmd += ["-stream_loop", "-1", "-i", str(music)]
        m = (f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{total},volume={cfg.get('music_gain', 0.55)},"
             f"afade=t=in:d=1.5,afade=t=out:st={total - 3}:d=3[mu]")
        fc.append(m)
        if clips:
            fc.append("[mu][sc]sidechaincompress=threshold=0.03:ratio=8:attack=80:release=700[mud]")
            fc.append("[mud][vo]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95[a]")
        else:
            fc.append("[mu]anull[a]")
    elif clips:
        fc.append("[vo]anull[a];[sc]anullsink")
    if fc:
        cmd += ["-filter_complex", ";".join(fc), "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac",
                "-b:a", "192k", "-t", str(total), str(out)]
    else:
        cmd += ["-c", "copy", str(out)]
    subprocess.run(cmd, check=True)
    silent.unlink()
    print("wrote", out, f"{total:.1f}s", "voice lines:", [(p.name, round(a, 1)) for p, a in clips], "music:", music.exists())


if __name__ == "__main__":
    mode, cfg_path = sys.argv[1], sys.argv[2]
    if mode == "plan":
        cfg, ents = load(cfg_path)
        lines = plan(cfg, ents)
        (cfg["_dir"] / "script.json").write_text(json.dumps(lines, indent=2, ensure_ascii=False), encoding="utf-8")
        for l in lines:
            print(f"{l['at']:7.1f}s  {l['text']}")
    elif mode == "still":
        cfg, ents = load(cfg_path)
        init(cfg_path, None, None)
        yr = float(sys.argv[3]) if len(sys.argv) > 3 else cfg["_years"][0]
        i = len(G["tl"]["yr"]) - 1 if yr < 0 else int(np.argmin(np.abs(G["tl"]["yr"] - yr)))
        out = cfg["_dir"] / (sys.argv[4] if len(sys.argv) > 4 else "preview.png")
        frame(i).save(out)
        print("wrote", out)
    elif mode == "render":
        render(cfg_path)
