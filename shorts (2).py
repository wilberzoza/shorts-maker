"""Video -> dialogue Shorts. Run in Colab (GPU runtime). Settings come from settings.json
(written by the notebook's settings cell); the values below are only defaults.
Steps: get video -> Whisper word timestamps -> Gemini picks moments ->
cut speech runs (pauses removed) -> clean voice -> 9:16 + captions + hook."""
import os, re, json, glob, datetime, itertools, subprocess, textwrap
from typing import TypedDict

# ---------------- DEFAULTS (overridden by settings.json) ----------------
SOURCE = "archive_search"   # archive_search | archive_id | upload | youtube
SEARCH_TITLE = "night of the living dead"
SEARCH_CHOICE = 0           # 0 = list results and stop; 1-8 = use that result
ARCHIVE_ID = ""
UPLOAD_PATH = ""
YOUTUBE_URL = ""
DESCRIPTION = ""            # a sentence about the video, helps Gemini pick
NOTES = ""                  # extra instructions for Gemini, e.g. "prefer emotional scenes"
MODE = "standalone"         # standalone | story
N_CLIPS = 5
TARGET_MIN = 30             # length of the SOURCE window Gemini picks (sec)
TARGET_MAX = 70
MIN_FINAL = 20              # clips shorter than this after pause removal are skipped
MAX_FINAL = 60              # clips longer than this are trimmed at the end
GAP = 0.40                  # silence longer than this between words is cut
PAD = 0.12                  # breathing room kept around each speech run
CLEAN = "demucs"            # demucs | denoise
WHISPER = "medium"
LANG = "en"                 # en | sw | auto
HOOK = True
CAPTIONS = True
MULTILINGUAL = False        # mixed-language speech (e.g. English + Swahili): auto language per stretch
MIN_WORDS = 300             # stop the run if fewer words are transcribed (0 = never stop)
SEPARATE_FOLDERS = True     # each run gets its own folder: out/<video>/<date_time>_<mode>
RUN_LABEL = ""
MERGE_CLIPS = False         # also join all finished clips into one video (merged.mp4)
MUSIC_PATH = ""             # your own music file, played quietly under the voice
MUSIC_VOLUME = 0.12
# ------------------------------------------------------------------------
ITEM_IDS = ["NightOfTheLivingDead-MPEG", "Night_Of_The_Living_Dead_raw_HD_WS",
            "NightOfTheLivingDead_228", "night-of-the-living-dead-1968-english",
            "NightOfTheLivingDead720p1968"]   # fallback when ARCHIVE_ID is blank
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]   # tried in order
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
OUT = "out"


def load_settings(path="settings.json"):
    if os.path.exists(path):
        for k, v in json.load(open(path)).items():
            if k.isupper() and k in globals():
                globals()[k] = v


def sh(cmd, cwd=None):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])
    return r


def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ---------------------------- getting the video ----------------------------
def get_movie(item_id):
    import internetarchive as ia
    item = ia.get_item(item_id)
    if not item.exists:
        raise ValueError(f"item '{item_id}' does not exist")
    desc = re.sub(r"<[^>]+>", " ", str(item.metadata.get("description", "")))
    exts = (".mp4", ".mkv", ".avi", ".mov", ".ogv", ".mpeg", ".mpg")
    vids = [f for f in item.files if f["name"].lower().endswith(exts)]
    if not vids:
        names = [f["name"] for f in item.files][:15]
        raise ValueError(f"item '{item_id}' has no video files. Files seen: {names}")
    small = [f for f in vids if int(f.get("size", 0)) < 2_000_000_000]
    best = max(small, key=lambda f: int(f["size"])) if small else min(vids, key=lambda f: int(f["size"]))
    print("Downloading:", best["name"], int(best["size"]) // 1_000_000, "MB")
    item.download(files=[best["name"]], destdir="data", verbose=False)
    return os.path.abspath(os.path.join("data", item_id, best["name"])), desc


def find_movie(ids):
    for i in ids:
        try:
            return get_movie(i)
        except Exception as e:
            print("Skipping", i, "->", str(e)[:200])
    raise SystemExit("None of the candidate items worked.")


def search_archive(title):
    import internetarchive as ia
    title = title.replace('"', " ").strip()
    q = f'title:"{title}" AND mediatype:movies'
    return list(itertools.islice(
        ia.search_items(q, fields=["identifier", "title", "downloads"], sorts=["downloads desc"]), 8))


def get_youtube(url):
    os.makedirs("data/yt", exist_ok=True)
    try:
        title = sh(["yt-dlp", "--no-playlist", "--skip-download", "--print", "title", url]).stdout.strip()
        sh(["yt-dlp", "--no-playlist", "-f", "bv*[height<=720]+ba/b[height<=720]/b",
            "--merge-output-format", "mp4", "-o", "data/yt/%(id)s.%(ext)s", url])
    except Exception as e:
        raise SystemExit("YouTube download failed (YouTube often blocks Colab). Download the video "
                         "on your phone, upload it, and use SOURCE = upload.\n" + str(e)[-300:])
    files = [f for f in glob.glob("data/yt/*") if not f.endswith((".part", ".ytdl"))]
    if not files:
        raise SystemExit("YouTube download produced no file. Use SOURCE = upload instead.")
    return os.path.abspath(max(files, key=os.path.getmtime)), (DESCRIPTION or title)


def get_source():
    if SOURCE == "upload":
        if not UPLOAD_PATH or not os.path.exists(UPLOAD_PATH):
            raise SystemExit(f"Upload file not found: '{UPLOAD_PATH}'. Upload it in the Files panel "
                             "and set UPLOAD_PATH, e.g. /content/myvideo.mp4")
        return os.path.abspath(UPLOAD_PATH), DESCRIPTION
    if SOURCE == "youtube":
        if not YOUTUBE_URL.strip():
            raise SystemExit("Set YOUTUBE_URL in the settings cell.")
        return get_youtube(YOUTUBE_URL.strip())
    if SOURCE == "archive_search":
        if not SEARCH_TITLE.strip():
            raise SystemExit("Set SEARCH_TITLE in the settings cell.")
        res = search_archive(SEARCH_TITLE)
        if not res:
            raise SystemExit(f"No archive.org movies found for '{SEARCH_TITLE}'.")
        if not 1 <= int(SEARCH_CHOICE) <= len(res):
            print(f"Top results for '{SEARCH_TITLE}':\n")
            for n, r in enumerate(res, 1):
                print(f"{n}. {r.get('title', '?')}  [{r.get('identifier')}]  downloads: {r.get('downloads')}")
            raise SystemExit("\nSet SEARCH_CHOICE to the number you want in the settings cell, "
                             "run that cell, then run this one again.")
        return get_movie(res[int(SEARCH_CHOICE) - 1]["identifier"])
    ids = [ARCHIVE_ID.strip()] if ARCHIVE_ID.strip() else ITEM_IDS
    return find_movie(ids)


# ------------------------------ transcription ------------------------------
def stem_of(movie):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(movie))[0])[:60]


def run_whisper(model, audio, lang):
    kw = dict(word_timestamps=True, vad_filter=True, language=lang)
    if MULTILINGUAL:
        kw.update(language=None, multilingual=True)
        try:
            segs, _ = model.transcribe(audio, **kw)
            return list(segs)
        except TypeError:
            print("This Whisper version has no multilingual mode; using auto language instead.")
            kw.pop("multilingual")
    segs, _ = model.transcribe(audio, **kw)
    return list(segs)


def transcribe(movie):
    cache = f"words_{stem_of(movie)}.json"   # one transcript per video
    meta = {"whisper": WHISPER, "lang": LANG, "multi": bool(MULTILINGUAL)}
    if os.path.exists(cache):
        data = json.load(open(cache))
        if isinstance(data, list):           # older cache without settings info: reuse
            return data
        if data.get("meta") == meta:
            return data["words"]
        print("Transcription settings changed; transcribing again.")
    # decode audio with ffmpeg ourselves (bypasses PyAV, which breaks on some Colab versions)
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", movie, "-vn", "-ac", "1", "-ar", "16000",
                        "-f", "f32le", "-"], capture_output=True)
    audio = np.frombuffer(r.stdout, dtype=np.float32)
    lang = None if LANG in ("", "auto") else LANG
    from faster_whisper import WhisperModel
    try:
        model = WhisperModel(WHISPER, device="cuda", compute_type="float16")
        segs = run_whisper(model, audio, lang)
    except Exception as e:
        print("GPU failed, using CPU (slow):", str(e)[:150])
        model = WhisperModel("small", device="cpu", compute_type="int8")
        segs = run_whisper(model, audio, lang)
    words = [{"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2)}
             for sg in segs for w in (sg.words or [])]
    json.dump({"meta": meta, "words": words}, open(cache, "w"))
    return words


# ------------------------------ Gemini picking ------------------------------
class Moment(TypedDict):
    start: float
    end: float
    part: int
    why: str
    setup: str


def parse_json(txt):
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    try:
        return json.loads(txt)
    except Exception:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", txt))


def make_prompt(desc, transcript):
    if MODE == "story":
        task = (f"Pick {N_CLIPS} consecutive story beats, in order, that together tell the main story "
                f"arc. Each is {TARGET_MIN}-{TARGET_MAX} seconds, with no overlaps. Number them "
                f"part 1 to {N_CLIPS}. For part 1, 'setup' introduces the situation; for later parts, "
                "'setup' is a 'Previously:' style line linking to the earlier part.")
    else:
        task = (f"Pick {N_CLIPS} moments, each {TARGET_MIN}-{TARGET_MAX} seconds, that work standalone: "
                "strong emotion, tension, a reveal, or a memorable exchange. No overlaps. "
                "Set 'part' to 1 for every moment.")
    extra = f"\nExtra instructions from the editor: {NOTES}\n" if NOTES.strip() else ""
    return f"""You pick dialogue moments from a video for vertical Shorts.
Description: {desc[:2000] or '(none given)'}

Transcript with [start-end] in seconds:
{transcript}

{task}
Start at the beginning of a sentence and end at the end of one. 'setup' is max 14 words,
no spoilers beyond the clip.{extra}
Return a JSON list only. Each item: start (seconds), end (seconds), part, why (short reason), setup."""


def pick_moments(words, desc, key):
    lines, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= 12 or w["w"].endswith((".", "?", "!")):
            lines.append(f'[{cur[0]["s"]:.1f}-{cur[-1]["e"]:.1f}] ' + " ".join(x["w"] for x in cur))
            cur = []
    if cur:
        lines.append(f'[{cur[0]["s"]:.1f}-{cur[-1]["e"]:.1f}] ' + " ".join(x["w"] for x in cur))
    prompt = make_prompt(desc, "\n".join(lines))
    from google import genai
    client = genai.Client(api_key=key)
    lo, hi = max(8, TARGET_MIN * 0.5), TARGET_MAX * 1.5
    clips, last = None, None
    for m in GEMINI_MODELS:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=m, contents=prompt,
                    config={"response_mime_type": "application/json",
                            "response_schema": list[Moment], "max_output_tokens": 8192})
                data = parse_json(resp.text)
                data = [{**d, "start": float(d["start"]), "end": float(d["end"])} for d in data]
                data = [d for d in data if lo <= d["end"] - d["start"] <= hi]
                if not data:
                    raise ValueError("no usable moments returned")
                clips = data
                print("Gemini model used:", m)
                break
            except Exception as e:
                last = e
                print(f"Model {m} attempt {attempt + 1} failed:", str(e)[:150])
        if clips:
            break
    if not clips:
        raise SystemExit(f"Gemini gave no usable result: {last}")
    return sorted(clips, key=lambda c: c["start"])


# --------------------------------- building ---------------------------------
def build(movie, words, c, i, n_total=None):
    n_total = n_total or N_CLIPS
    d = os.path.abspath(f"{OUT}/clip{i}")
    os.makedirs(d, exist_ok=True)
    ws = [w for w in words if w["s"] >= c["start"] - 0.2 and w["e"] <= c["end"] + 0.2]
    if len(ws) < 5:
        print(f"clip{i}: too few words, skipped")
        return None

    # 1) speech runs: split wherever the gap between words exceeds GAP
    runs = [[ws[0]]]
    for w in ws[1:]:
        if w["s"] - runs[-1][-1]["e"] > GAP:
            runs.append([w])
        else:
            runs[-1].append(w)
    segs = [(max(r[0]["s"] - PAD, 0), r[-1]["e"] + PAD, r) for r in runs]

    def total(sg):
        return sum(e - s for s, e, _ in sg)

    trimmed = False
    while total(segs) > MAX_FINAL and len(segs) > 1:
        segs.pop()
        trimmed = True
    if total(segs) < MIN_FINAL:
        print(f"clip{i}: only {total(segs):.0f}s after cutting pauses (min {MIN_FINAL}s), skipped")
        return None

    # 2) cut + concat the runs (seek near the clip first so it is fast)
    base = max(0, segs[0][0] - 1)
    span = segs[-1][1] - base + 1
    fc = []
    for k, (s, e, _) in enumerate(segs):
        a, b = s - base, e - base
        fc.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{k}]")
        fc.append(f"[0:a]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[a{k}]")
    fc.append("".join(f"[v{k}][a{k}]" for k in range(len(segs))) +
              f"concat=n={len(segs)}:v=1:a=1[v][a]")
    open(f"{d}/fc.txt", "w").write(";\n".join(fc))
    sh(["ffmpeg", "-y", "-ss", f"{base:.3f}", "-t", f"{span:.3f}", "-i", movie,
        "-filter_complex_script", "fc.txt", "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "raw.mp4"], cwd=d)

    # 3) captions on the NEW timeline (3 words per cue)
    t, tw = 0.0, []
    for s, e, r in segs:
        for w in r:
            tw.append((t + (w["s"] - s), t + (w["e"] - s), w["w"]))
        t += e - s
    cues = []
    for j in range(0, len(tw), 3):
        g = tw[j:j + 3]
        cues.append(f"{len(cues) + 1}\n{srt_time(g[0][0])} --> {srt_time(g[-1][1])}\n" +
                    " ".join(x[2] for x in g) + "\n")
    open(f"{d}/cap.srt", "w").write("\n".join(cues))

    # 4) voice cleanup
    sh(["ffmpeg", "-y", "-i", "raw.mp4", "-vn", "-ac", "2", "-ar", "44100", "raw.wav"], cwd=d)
    src, denoise = "raw.wav", True
    if CLEAN == "demucs":
        try:
            sh(["demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", "sep", "raw.wav"], cwd=d)
            src, denoise = "sep/htdemucs/raw/vocals.wav", False
        except Exception as ex:
            print(f"clip{i}: demucs failed, using denoise only:", str(ex)[:200])
    af = "highpass=f=80," + ("afftdn=nr=12," if denoise else "") + "loudnorm=I=-14:TP=-1.5"
    sh(["ffmpeg", "-y", "-i", src, "-af", af, "-ar", "44100", "-ac", "2", "clean.wav"], cwd=d)

    # 5) 9:16 blurred-background layout + hook text + captions (+ optional music)
    vf = ("[0:v]split[a][b];"
          "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];"
          "[b]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2")
    if HOOK and os.path.exists(FONT) and c.get("setup"):
        hook = textwrap.fill(c["setup"], 24)
        if MODE == "story":
            hook = f"PART {c.get('part') or i} / {n_total}\n" + hook
        open(f"{d}/hook.txt", "w").write(hook)
        vf += (f",drawtext=fontfile={FONT}:textfile=hook.txt:fontsize=56:fontcolor=white:"
               "box=1:boxcolor=black@0.6:boxborderw=22:x=(w-text_w)/2:y=220:"
               "enable='between(t,0,2.5)'")
    if CAPTIONS:
        vf += (",subtitles=cap.srt:force_style='FontName=DejaVu Sans,FontSize=10,Bold=1,"
               "Outline=2,Alignment=2,MarginV=60'")
    vf += "[vout]"
    cmd = ["ffmpeg", "-y", "-i", "raw.mp4", "-i", "clean.wav"]
    music = (MUSIC_PATH or "").strip()
    use_music = bool(music) and os.path.exists(music)
    if music and not use_music:
        print(f"clip{i}: music file not found ({music}), continuing without music")
    amap = "1:a"
    if use_music:
        cmd += ["-stream_loop", "-1", "-i", os.path.abspath(music)]
        vf += (";[1:a]asplit=2[v1][v2];"
               f"[2:a]volume={MUSIC_VOLUME},aformat=sample_rates=44100:channel_layouts=stereo[m];"
               "[m][v1]sidechaincompress=threshold=0.04:ratio=10:attack=20:release=500[md];"
               "[v2][md]amix=inputs=2:duration=first:normalize=0,"
               f"afade=t=out:st={max(t - 1.5, 0):.2f}:d=1.5[aout]")
        amap = "[aout]"
    cmd += ["-filter_complex", vf, "-map", "[vout]", "-map", amap, "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", "-shortest", "final.mp4"]
    sh(cmd, cwd=d)
    note = " (trimmed to fit max length)" if trimmed else ""
    print(f"clip{i} done ({t:.0f}s){note}: {c.get('why', '')}")
    return f"{d}/final.mp4"


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def merge_clips(paths, out):
    paths = [p for p in paths if p]
    if len(paths) < 2:
        print("Merge skipped: need at least 2 finished clips.")
        return None
    lst = os.path.abspath(f"{out}/merge_list.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in paths))
    dest = os.path.abspath(f"{out}/merged.mp4")
    want = sum(duration(p) for p in paths)
    sh(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", dest])
    if abs(duration(dest) - want) > 2:          # copy gave odd timing: re-encode to be safe
        print("Fast merge had timing problems; re-encoding (slower)...")
        sh(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "160k",
            "-ar", "44100", "-ac", "2", dest])
    print(f"Merged video: {dest} ({duration(dest):.0f}s)")
    return dest


def main():
    global OUT
    load_settings()
    try:
        from google.colab import userdata
        key = userdata.get("GEMINI_KEY")
    except Exception:
        key = os.environ.get("GEMINI_KEY")
    assert key, "Add a Colab secret named GEMINI_KEY (key icon in the left sidebar)"
    movie, desc = get_source()
    words = transcribe(movie)
    print(len(words), "words transcribed")
    if MIN_WORDS and len(words) < int(MIN_WORDS):
        raise SystemExit(f"\nStopping: only {len(words)} words found (minimum {MIN_WORDS}). This video "
                         "has too little speech for this tool. Pick another video, or set MIN_WORDS to 0.")
    OUT = f"out/{stem_of(movie)}"
    if SEPARATE_FOLDERS:
        label = re.sub(r"[^A-Za-z0-9_-]+", "_", (RUN_LABEL or "").strip())
        OUT += f"/{datetime.datetime.now():%m%d_%H%M}_{MODE}" + (f"_{label}" if label else "")
    os.makedirs(OUT, exist_ok=True)
    clips = pick_moments(words, desc, key)
    json.dump(clips, open(f"{OUT}/picks.json", "w"), indent=2)
    finals = []
    for i, c in enumerate(clips, 1):
        try:
            finals.append(build(movie, words, c, i, len(clips)))
        except Exception as e:
            print(f"clip{i} failed:", str(e)[-600:])
    if MERGE_CLIPS:
        try:
            merge_clips(finals, OUT)
        except Exception as e:
            print("Merge failed:", str(e)[-400:])
    print(f"Finished. Files: {OUT}/clip*/final.mp4")


if __name__ == "__main__":
    main()
