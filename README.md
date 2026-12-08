# Bar-chart-race videos

Generates 1080x1350, 24 fps "ranking race" videos (16 bars, round flags, year counter, corner object, medals at the end) with narration and background music. Everything runs locally and free: no paid services.

## One-time setup

    ./setup.sh        # needs ffmpeg; downloads the Kokoro voice model (~350 MB, not stored in the repo)

With `uv` installed nothing else is needed; without it, setup installs `requirements.txt` with pip and the tool scripts are run with plain `python3` instead of `uv run --with ...`.

## Make a video

Each video is a folder under `videos/<slug>/` with a `config.json` (see `videos/japan/config.json`).

    # 1. data: "immigrants in <country> by origin" from the UN DESA file (other topics: write the CSV yourself)
    uv run --with openpyxl --with pycountry python tools/extract_undesa.py "Australia"
    # 2. narration script from the data -> videos/<slug>/script.json (editable)
    ./run.sh plan videos/<slug>/config.json
    # 3. voice -> videos/<slug>/voice/01.mp3 ...   (or drop in your own files with those names)
    uv run --with kokoro-onnx --with soundfile python tools/make_voice.py videos/<slug> am_michael 0.95
    # 4. music -> videos/<slug>/music.mp3   (args: seconds bpm key-shift seed)
    uv run --with numpy --with scipy python tools/make_music.py videos/<slug>/music.wav 160 84 0 1
    ffmpeg -y -i videos/<slug>/music.wav -b:a 192k videos/<slug>/music.mp3
    # 5. preview one frame, then render videos/<slug>/final.mp4
    ./run.sh still  videos/<slug>/config.json 2010
    ./run.sh render videos/<slug>/config.json

## Data format (any topic)

A wide CSV: `name,code,<year>,<year>,...` where `code` is the ISO-2 flag code (flags are fetched from flagcdn.com and cached in `assets/flags`). An optional `color` column overrides bar colours. Values between the listed years are interpolated linearly.

## Config fields

`title`, `title_flag`, `data`, `place`, `unit`, `source`, `credit`, `hero` (transparent PNG for the corner object; `tools/cutout_sky.py` cuts one out of a clear-sky photo), `channel` (`name`, `handle`, `logo`), and optional `seconds_per_year` (4.46), `outro_hold`, `rows` (16), `voice_gain`, `music_gain`, `narration` (templates for the spoken lines).

## Credits

Data: UN DESA, International Migrant Stock 2024 (CC BY 3.0 IGO). Fonts: DejaVu Sans, Liberation Sans. The Japan sample's aircraft photo is by N509FZ, Wikimedia Commons (CC BY-SA 4.0).
