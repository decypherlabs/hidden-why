"""Gazab Kyun Flow Short (owner, 8 Dec 2026): Google Flow/Gemini clips (logo already over the Gemini mark, clips/sN.mp4)
+ Aman's narration (vo/vo-NN.wav from narrate.yml) + kinetic coloured captions + GK subscribe animation.
The clips' own sound stays (owner: "it has few effects that are good"), ducked under the voice.

    python3 build.py            -> out/flow-gk01-driver-change.mp4
"""
import json
import subprocess
import sys
from pathlib import Path

EP = Path(__file__).resolve().parent
RB = EP.parents[2]
FONT_DIR = RB / "hidden-why" / "brand" / "devlok-katha" / "fonts"   # Hind-Bold (Devanagari)
MUSIC = RB / "hidden-why" / "kit" / "music" / "mixkit-silent-descent-614.mp3"
CTA = RB / "studio" / "cta" / "gazab-kyun.mov"
OUT = EP / "out" / "flow-gk01-driver-change.mp4"
GAP = 0.22
YELLOW, WHITE = (255, 194, 26), (255, 255, 255)
KEY = {"ड्राइवर", "बदल", "दस", "ब्रेथ", "टेस्ट", "चल", "सो", "सब्सक्राइब"}

# segment: clip, start in clip, narration lines, lead, tail, minimum length
SEGS = [("s1", 0.0, [0, 1], 0.35, 0.25, 0),
        ("s2", 0.0, [2, 3], 0.1, 0.25, 0),
        ("s3", 0.0, [4, 5], 0.1, 0.7, 0),
        ("s4", 0.0, [], 0, 0, 1.4),
        ("s1", 6.2, [6], 0.15, 0.3, 0),
        ("s4", 1.4, [7], 0.15, 1.6, 0)]


def dur(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)]))


def captions(ev, total, fps=30):
    """Kinetic captions as one transparent video (this ffmpeg has no libass/drawtext): each event is a PNG, the
    spoken word bigger for its first 0.1 s (pop), joined with the concat demuxer. Hindi shaping via Pillow + raqm."""
    from PIL import Image, ImageDraw, ImageFont
    font = lambda sz: ImageFont.truetype(str(FONT_DIR / "Hind-Bold.ttf"), sz, layout_engine=ImageFont.Layout.RAQM)
    F, FP = font(92), font(108)
    d = EP / "out" / "cap"
    d.mkdir(parents=True, exist_ok=True)
    blank = d / "blank.png"
    Image.new("RGBA", (1080, 1920), (0, 0, 0, 0)).save(blank)

    def frame(ch, k, pop, name):
        im = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        fonts = [FP if (j == k and pop) else F for j in range(len(ch))]
        sp = F.getlength(" ")
        ws = [fonts[j].getlength(w) for j, w in enumerate(ch)]
        x = (1080 - sum(ws) - sp * (len(ch) - 1)) / 2
        for j, w in enumerate(ch):
            col = YELLOW if j == k or w.strip("!?।") in KEY else WHITE
            dr.text((x + 4, 1205 + 5), w, font=fonts[j], fill=(0, 0, 0, 140), anchor="ls", stroke_width=8, stroke_fill=(0, 0, 0, 140))
            dr.text((x, 1205), w, font=fonts[j], fill=col, anchor="ls", stroke_width=7, stroke_fill=(0, 0, 0))
            x += ws[j] + sp
        im.save(name)
        return name

    lst, t, n = [], 0.0, 0
    for s, e, ch, k in ev:
        if s > t + 0.01:
            lst.append((blank, s - t))
        pop = min(0.1, (e - s) / 2)
        lst.append((frame(ch, k, True, d / f"{n:03d}a.png"), pop))
        lst.append((frame(ch, k, False, d / f"{n:03d}b.png"), e - s - pop))
        t, n = e, n + 1
    lst.append((blank, max(0.1, total - t)))
    txt = d / "list.txt"
    txt.write_text("".join(f"file '{p}'\nduration {du:.3f}\n" for p, du in lst) + f"file '{blank}'\n")
    out = EP / "out" / "captions.mov"
    subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(txt),
                    "-vf", f"fps={fps}", "-c:v", "qtrle", "-pix_fmt", "argb", "-t", f"{total:.3f}", str(out)], check=True)
    return out


def ts(t):
    h, t = divmod(t, 3600)
    m, s = divmod(t, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def main():
    script = json.loads((EP / "script.json").read_text())
    lines = [s["vo"] for sec in script["sections"] for s in sec["shots"]]
    vo = sorted((EP / "vo").glob("vo-*.wav"))
    assert len(vo) == len(lines), (len(vo), len(lines))
    d = [dur(p) for p in vo]

    plan, t, at = [], 0.0, {}
    for clip, cs, ls, lead, tail, mn in SEGS:
        x = lead
        for i in ls:
            at[i] = t + x
            x += d[i] + GAP
        n = max(mn, x - (GAP if ls else 0) + tail)
        avail = dur(EP / "clips" / f"{clip}.mp4") - cs
        plan.append((clip, cs, n, max(1.0, n / avail)))  # slowed only if the clip is shorter than its lines
        t += n
    total = t

    # captions: 2-3 words at a time, the spoken word pops in yellow
    ev = []
    for i, text in enumerate(lines):
        words = [w for w in text.replace("…", " ").replace(":", " ").replace(",", " ").split() if w]
        wt = sum(len(w) for w in words)
        cur, chunks = [], []
        for w in words:
            cur.append(w)
            if len(cur) == 3 or w[-1] in "!?।":
                chunks.append(cur); cur = []
        if cur:
            chunks.append(cur)
        s = at[i]
        for ch in chunks:
            for k, w in enumerate(ch):
                e = s + d[i] * len(w) / wt
                ev.append((s, e, ch, k))
                s = e
    cap = captions(ev, total)
    # picture + the clips' own sound, cut to the plan
    inp, fv, fa = [], [], []
    for n, (clip, cs, ln, k) in enumerate(plan):
        inp += ["-ss", f"{cs:.3f}", "-i", str(EP / "clips" / f"{clip}.mp4")]
        fv.append(f"[{n}:v]setpts={k:.4f}*(PTS-STARTPTS),trim=0:{ln:.3f},setpts=PTS-STARTPTS,fps=30[v{n}]")
        fa.append(f"[{n}:a]atrim=0:{ln / k:.3f},asetpts=PTS-STARTPTS,apad,atrim=0:{ln:.3f},aresample=48000[a{n}]")
    m = len(plan)
    for i, p in enumerate(vo):
        inp += ["-i", str(p)]
    inp += ["-stream_loop", "-1", "-i", str(MUSIC), "-i", str(CTA), "-i", str(cap)]
    mu, ct = m + len(vo), m + len(vo) + 1
    cta_at = plan and sum(p[2] for p in plan[:-1]) + 1.2
    f = fv + fa
    f.append("".join(f"[v{n}]" for n in range(m)) + f"concat=n={m}:v=1:a=0[vc]")
    f.append("".join(f"[a{n}]" for n in range(m)) + f"concat=n={m}:v=0:a=1,volume=0.75[sfx]")
    for i in range(len(vo)):
        ms = int(at[i] * 1000)
        f.append(f"[{m + i}:a]aresample=48000,adelay={ms}|{ms}[n{i}]")
    f.append("".join(f"[n{i}]" for i in range(len(vo))) + f"amix=inputs={len(vo)}:normalize=0,apad,atrim=0:{total:.3f}[voice]")
    f.append("[voice]asplit[vk][vm]")
    f.append(f"[{mu}:a]atrim=0:{total:.3f},volume=0.09,afade=t=out:st={total - 1.5:.3f}:d=1.5[mus]")
    f.append(f"[sfx][mus]amix=inputs=2:normalize=0[bed]")
    f.append("[bed][vk]sidechaincompress=threshold=0.03:ratio=5:attack=20:release=350[duck]")
    f.append(f"[{ct}:a]adelay={int(cta_at * 1000)}|{int(cta_at * 1000)},volume=0.6[ctaa]")
    f.append(f"[duck][vm][ctaa]amix=inputs=3:normalize=0,atrim=0:{total:.3f},loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
    f.append(f"[{ct}:v]crop=1300:360:310:0,scale=1080:299,setpts=PTS-STARTPTS+{cta_at:.3f}/TB[cta]")
    f.append(f"[vc][cta]overlay=0:1330:eof_action=pass:format=auto[vk2]")
    f.append(f"[{ct + 1}:v]setpts=PTS-STARTPTS[cap]")
    f.append("[vk2][cap]overlay=0:0:format=auto[vout]")
    cmd = ["nice", "-n", "15", "ffmpeg", "-v", "error", "-y", *inp, "-filter_complex", ";".join(f),
           "-map", "[vout]", "-map", "[aout]", "-t", f"{total:.3f}", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-threads", "2", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(OUT)]
    subprocess.run(cmd, check=True)
    print(json.dumps({"out": str(OUT), "seconds": round(total, 2), "lines_at": {k: round(v, 2) for k, v in at.items()},
                      "segments": [(c, round(n, 2), round(k, 2)) for c, _, n, k in plan]}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
