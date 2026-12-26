"""The episode thumbnail: the whole airplane on the right, a circular zoom bubble magnifying one detail
(the window), a red arrow pointing at the bubble, and 2-4 words left (brand rule: open the question,
never answer it; the sting word in the red box).

    python pipeline/thumb.py episodes/<slug>/script.json out/<slug>/   ->  thumb.jpg (1280x720)

thumbnail.layout "face" (after The Infographics Show, the niche's top long-form page): the painting is one
person with an extreme emotion filling the frame, a 2-4 word statement in heavy white caps across the top
(the *word* in yellow), and the zoom bubble, if any, small at the bottom right.
"""
import json

import numpy as np
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brand"))
import brand_kit as K  # noqa: E402  (display font, grain, colours)
sys.path.insert(0, str(ROOT / "pipeline"))

W, H = 1280, 720


def plane(out):
    """The thumbnail painting, or, for a channel whose thumbnails come from ChatGPT (brand "thumb_by_owner"), the
    episode's first painting: a stand-in thumb.jpg the owner's image replaces (11 Nov 2026)."""
    p = out / "thumb-plane.png"
    if p.exists():
        return p
    shot = next(iter(sorted(out.glob("shot-*.png"))), None)
    if shot:
        return shot
    # 26 Dec 2026: gk-60 was all Flow clips, no painting at all: a frame from the middle of its first clip
    import subprocess
    clip = next(iter(sorted((out / "flow").glob("*.mp4"))), None) if (out / "flow").is_dir() else None
    if clip:
        f = out / "thumb-frame.png"
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-ss", "2", "-i", str(clip),
                        "-frames:v", "1", str(f)], check=False)
        if f.exists():
            return f
    return p


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return img.crop(((img.width - w) // 2, (img.height - h) // 2, (img.width - w) // 2 + w, (img.height - h) // 2 + h))


def arrow(d, start, end, width=22, head=56):
    import math
    (x0, y0), (x1, y1) = start, end
    a = math.atan2(y1 - y0, x1 - x0)
    bx, by = x1 - head * math.cos(a), y1 - head * math.sin(a)
    d.line((x0, y0, bx, by), fill=K.RED, width=width)
    d.polygon([(x1, y1), (bx + head * 0.6 * math.sin(a), by - head * 0.6 * math.cos(a)),
               (bx - head * 0.6 * math.sin(a), by + head * 0.6 * math.cos(a))], fill=K.RED)


def ll_layout(script, out):
    """Logos & Legends (owner, 7 Nov 2026, after Live Hindi / HinExp / The Quiet Story / inspiretomind): the product or
    place fills the frame; the left side darkens for 2-4 huge words in two colours (white, yellow; the *starred* word
    in red-orange) with a heavy outline and drop shadow; a red falling or green rising arrow for a fall or a rise
    ("trend"); the small crest in a corner."""
    from PIL import ImageFilter
    th = script["thumbnail"]
    img = cover(Image.open(plane(out)).convert("RGB"), W, H)
    shade = Image.new("L", (W, H))
    sd = ImageDraw.Draw(shade)
    for x in range(W):
        sd.line((x, 0, x, H), fill=int(170 * max(0.0, 1 - x / (W * 0.62)) ** 1.3))
    img.paste(Image.new("RGB", (W, H), (8, 8, 10)), mask=shade)
    fp = K.HERE / "logos-and-legends" / "fonts" / "Mukta-Bold.ttf"
    font = lambda n: ImageFont.truetype(str(fp if fp.exists() else K.HERE / K.B["fonts"]["display"]), n,
                                        layout_engine=ImageFont.Layout.RAQM)
    raw = th["text"].replace("|", " ").split()
    half = (len(raw) + 1) // 2
    lines = [raw[:half], raw[half:]] if len(raw) > 2 else [raw]
    d = ImageDraw.Draw(img)
    size = 190
    while size > 80 and max(d.textlength(" ".join(w.strip("*") for w in ln), font=font(size)) for ln in lines) > W * 0.58:
        size -= 6
    f = font(size)
    colours = [(255, 255, 255), (255, 214, 0)]
    sh = Image.new("L", (W, H), 0)
    y0 = H * 0.5 - (len(lines) - 1) * size * 0.55
    for i, ln in enumerate(lines):
        ImageDraw.Draw(sh).text((60 + 10, y0 + i * size * 1.1 + 12), " ".join(w.strip("*") for w in ln), font=f, anchor="lm",
                                fill=255, stroke_width=14, stroke_fill=255)
    img.paste(Image.new("RGB", (W, H), (0, 0, 0)), mask=sh.filter(ImageFilter.GaussianBlur(14)).point(lambda v: int(v * 0.85)))
    d = ImageDraw.Draw(img)
    k = 0
    for i, ln in enumerate(lines):
        x, y = 60, y0 + i * size * 1.1
        for w in ln:
            t = w.strip("*")
            col = (255, 74, 46) if w.startswith("*") else colours[k % 2]
            d.text((x, y), t, font=f, anchor="lm", fill=col, stroke_width=max(10, size // 14), stroke_fill=(0, 0, 0))
            x += d.textlength(t + " ", font=f)
            k += 1
    trend = th.get("trend")
    if trend in ("rise", "fall"):  # a thick arrow, bottom-right
        c = (40, 200, 90) if trend == "rise" else (235, 40, 40)
        (x0, y0a), (x1, y1a) = ((W * 0.70, H * 0.86), (W * 0.93, H * 0.58)) if trend == "rise" else ((W * 0.70, H * 0.58), (W * 0.93, H * 0.86))
        d.line((x0, y0a, x1, y1a), fill=(0, 0, 0), width=52)
        d.line((x0, y0a, x1, y1a), fill=c, width=34)
        import math
        ang = math.atan2(y1a - y0a, x1 - x0)
        pts = [(x1 + 20 * math.cos(ang), y1a + 20 * math.sin(ang)),
               (x1 - 95 * math.cos(ang - 0.5), y1a - 95 * math.sin(ang - 0.5)),
               (x1 - 95 * math.cos(ang + 0.5), y1a - 95 * math.sin(ang + 0.5))]
        d.polygon(pts, fill=c, outline=(0, 0, 0), width=8)
    lg = K.asset("logo.png")
    if lg.exists():
        crest = Image.open(lg).convert("RGBA").resize((110, 110), Image.LANCZOS)
        m = Image.new("L", (110, 110), 0)
        ImageDraw.Draw(m).ellipse((0, 0, 109, 109), fill=255)
        img.paste(crest, (W - 140, 30), m)
    K.grain(img).save(out / "thumb.jpg", quality=95)
    print(out / "thumb.jpg")


SERIES_NAME = {"ramayan": "रामायण", "gita": "भगवद गीता"}  # config/dk_series.json "name"


def series_badge(img, script, cx):
    """A series episode's number on a saffron plaque above the words (owner, 15 Nov 2026: "the thumbnail and title
    should have the episode number"): "रामायण • EPISODE 1", so the next one is easy to spot in a feed."""
    d = ImageDraw.Draw(img)
    text = f"{SERIES_NAME.get(script['series'], script['series'])}  •  EPISODE {script['series_ep']}"
    f = K.display(40)
    tw = d.textlength(text, font=f)
    px, py = 22, 10
    x0, y0 = cx - tw / 2 - px, 28
    box = (x0, y0, x0 + tw + 2 * px, y0 + 40 + 2 * py)
    d.rounded_rectangle((box[0] + 6, box[1] + 6, box[2] + 4, box[3] + 6), 12, fill=(10, 6, 4))  # shadow
    d.rounded_rectangle(box, 12, fill=(245, 140, 30), outline=(20, 10, 4), width=4)
    d.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), text, font=f, anchor="mm", fill=(25, 12, 4))


def epic_layout(script, out):
    """Mythology long-form (owner, 7 Nov 2026: "DK's long-form thumbnail not at all good"; after the niche's top
    painted thumbnails: Divya Katha's सती कथा, Katha Sagar's लंका दहन): the iconic moment fills the frame with the
    hero on the left, the right side darkens into a stage for 2-3 huge stacked words in glowing saffron-gold with a
    heavy dark outline (the *starred* word in fire orange). No inset bubble."""
    from PIL import ImageFilter
    th = script["thumbnail"]
    img = cover(Image.open(plane(out)).convert("RGB"), W, H)
    shade = Image.new("L", (W, H))
    sd = ImageDraw.Draw(shade)
    for x in range(W):  # the right ~45% darkens for the words; the hero on the left stays bright
        sd.line((x, 0, x, H), fill=int(185 * max(0.0, (x - W * 0.45) / (W * 0.55)) ** 1.2))
    img.paste(Image.new("RGB", (W, H), (12, 8, 6)), mask=shade)
    # two lines, balanced: the starred word keeps its star for colour
    raw = th["text"].replace("|", " ").split()
    half = (len(raw) + 1) // 2
    lines = [raw[:half], raw[half:]] if len(raw) > 1 else [raw]
    d = ImageDraw.Draw(img)
    box_w = W * 0.5
    top = 100 if script.get("series") and script.get("series_ep") else 0  # room for the episode plaque
    size = 210
    while size > 80:
        f = K.display(size)
        if max(d.textlength(" ".join(w.replace("*", "") for w in ln), font=f) for ln in lines) <= box_w and \
                len(lines) * size * 1.08 <= (H - top) * 0.8:
            break
        size -= 6
    f = K.display(size)
    cx, y0 = W * 0.73, top + (H - top - len(lines) * size * 1.08) / 2 + size * 0.5
    glow = Image.new("L", (W, H), 0)
    gd = ImageDraw.Draw(glow)
    for i, ln in enumerate(lines):
        gd.text((cx, y0 + i * size * 1.08), " ".join(w.replace("*", "") for w in ln), font=f, anchor="mm", fill=255)
    img.paste(Image.new("RGB", (W, H), (255, 140, 30)), mask=glow.filter(ImageFilter.GaussianBlur(18)).point(lambda v: int(v * 0.55)))
    sh = Image.new("L", (W, H), 0)  # a soft drop shadow under the words: depth, like the winners' 3D titles
    sdr = ImageDraw.Draw(sh)
    for i, ln in enumerate(lines):
        sdr.text((cx + size * 0.05, y0 + i * size * 1.08 + size * 0.07), " ".join(w.replace("*", "") for w in ln),
                 font=f, anchor="mm", fill=255, stroke_width=max(8, size // 18), stroke_fill=255)
    img.paste(Image.new("RGB", (W, H), (0, 0, 0)), mask=sh.filter(ImageFilter.GaussianBlur(10)).point(lambda v: int(v * 0.8)))
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        y = y0 + i * size * 1.08
        text = " ".join(w.replace("*", "") for w in ln)
        x = cx - d.textlength(text, font=f) / 2
        for w in ln:
            t = w.replace("*", "")
            d.text((x, y), t, font=f, anchor="lm", fill=(20, 10, 4), stroke_width=max(8, size // 18), stroke_fill=(20, 10, 4))
            # the letters in a metal-fire gradient, like the niche's winners: light gold at the top, deep orange below
            m = Image.new("L", (W, H), 0)
            ImageDraw.Draw(m).text((x, y), t, font=f, anchor="lm", fill=255)
            top, bot = ((255, 150, 40), (205, 45, 10)) if "*" in w else ((255, 236, 170), (240, 150, 40))
            grad = Image.new("RGB", (W, H))
            gdr = ImageDraw.Draw(grad)
            bb = m.getbbox() or (0, int(y - size * 0.55), W, int(y + size * 0.55))
            y1, y2 = bb[1], bb[3] + 1  # the word's real height, matras above the line included
            for yy in range(max(0, y1), min(H, y2)):
                k = (yy - y1) / max(1, y2 - y1)
                gdr.line((0, yy, W, yy), fill=tuple(int(a + (b - a) * k) for a, b in zip(top, bot)))
            img.paste(grad, mask=m)
            # a bevel: a bright band along the letters' top edges (the letter minus itself shifted down)
            from PIL import ImageChops
            band = ImageChops.subtract(m, m.transform(m.size, Image.AFFINE, (1, 0, 0, 0, 1, -max(3, size // 45))))
            img.paste(Image.new("RGB", (W, H), (255, 250, 225)), mask=band.point(lambda v: int(v * 0.7)))
            d = ImageDraw.Draw(img)
            x += d.textlength(t + " ", font=f)
    if script.get("series") and script.get("series_ep"):
        series_badge(img, script, cx)
    K.grain(img).save(out / "thumb.jpg", quality=95)
    print(out / "thumb.jpg")


def face_layout(script, out):
    th = script["thumbnail"]
    img = cover(Image.open(plane(out)).convert("RGB"), W, H)
    shade = Image.new("L", (W, H))
    sd = ImageDraw.Draw(shade)
    for y in range(H):  # darken the top for the words
        sd.line((0, y, W, y), fill=int(200 * max(0.0, 1 - y / (H * 0.42)) ** 1.6))
    img.paste(Image.new("RGB", (W, H), K.INK), mask=shade)
    d = ImageDraw.Draw(img)
    words = th["text"].replace("|", " ").split()
    f = K.display(170)
    sp = lambda f: d.textlength(" ", font=f)
    total = lambda f: sum(d.textlength(w.replace("*", "").upper(), font=f) for w in words) + sp(f) * (len(words) - 1)
    while total(f) > W - 80 and f.size > 70:
        f = K.display(f.size - 6)
    x, y = (W - total(f)) / 2, 30 + f.size * 0.55
    for w in words:
        t = w.replace("*", "").upper()
        d.text((x, y), t, font=f, anchor="lm", fill=K.YEL if "*" in w else K.BONE, stroke_width=10, stroke_fill=K.INK)
        x += d.textlength(t, font=f) + sp(f)
    # FLUX paints no thumb-zoom.png (8 Nov 2026: six LL builds failed here): the inset only when it exists
    if th.get("zoom_diagram") or (th.get("zoom") and (out / "thumb-zoom.png").exists()):
        r, cx, cy = 120, W - 160, H - 150
        if th.get("zoom_diagram"):
            from diagram import DIAGRAMS
            dg = DIAGRAMS[th["zoom_diagram"]]()
            zx, zy, zr = th.get("zoom_crop", (960, 540, 330))
            zoom = cover(dg.crop((zx - zr, zy - zr, zx + zr, zy + zr)), 2 * r, 2 * r)
        else:
            zoom = cover(Image.open(out / "thumb-zoom.png").convert("RGB"), 2 * r, 2 * r)
        m = Image.new("L", (2 * r, 2 * r), 0)
        ImageDraw.Draw(m).ellipse((0, 0, 2 * r, 2 * r), fill=255)
        img.paste(zoom, (cx - r, cy - r), m)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=K.BONE, width=8)
        d.ellipse((cx - r - 8, cy - r - 8, cx + r + 8, cy + r + 8), outline=K.RED, width=8)
    K.grain(img).save(out / "thumb.jpg", quality=95)
    print(out / "thumb.jpg")


def hero_layout(script, out):
    """One hero + a red circle (owner, 15 Nov 2026: "I don't like the comparison/split pattern"): the painting fills
    the frame, 2-4 huge words across the top (the *starred* one yellow), and a thick red circle with an arrow on the
    one strange detail, which the painting prompt places at "mark" (x, y in 0-1; default the right-centre)."""
    th = script["thumbnail"]
    img = cover(Image.open(plane(out)).convert("RGB"), W, H)
    shade = Image.new("L", (W, H))
    sd = ImageDraw.Draw(shade)
    for y in range(H):  # darken the top for the words
        sd.line((0, y, W, y), fill=int(200 * max(0.0, 1 - y / (H * 0.4)) ** 1.6))
    img.paste(Image.new("RGB", (W, H), K.INK), mask=shade)
    d = ImageDraw.Draw(img)
    words = th.get("text", "").replace("|", " ").split()
    f = K.display(150)
    sp = lambda f: d.textlength(" ", font=f)
    total = lambda f: sum(d.textlength(w.replace("*", "").upper(), font=f) for w in words) + sp(f) * (len(words) - 1)
    while words and total(f) > W - 80 and f.size > 70:
        f = K.display(f.size - 6)
    x, y = (W - total(f)) / 2, 28 + f.size * 0.55
    for w in words:
        t = w.replace("*", "").upper()
        d.text((x, y), t, font=f, anchor="lm", fill=K.YEL if "*" in w else K.BONE, stroke_width=10, stroke_fill=K.INK)
        x += d.textlength(t, font=f) + sp(f)
    mx, my = th.get("mark") or (0.66, 0.6)
    cx, cy, r = W * float(mx), H * float(my), 92
    for col, wd in ((K.INK, 18), ((230, 30, 30), 10)):  # a dark rim under the red, so it reads on any colour
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=col, width=wd)
    # the arrow comes in from the emptier side, its head stopping at the circle
    side = -1 if cx > W / 2 else 1
    ax0, ay0 = cx + side * (r + 210), cy + 150
    ang = np.arctan2(cy - ay0, cx - ax0)
    ax1, ay1 = cx - np.cos(ang) * (r + 12), cy - np.sin(ang) * (r + 12)
    head = [(ax1, ay1), (ax1 - 48 * np.cos(ang - 0.5), ay1 - 48 * np.sin(ang - 0.5)),
            (ax1 - 48 * np.cos(ang + 0.5), ay1 - 48 * np.sin(ang + 0.5))]
    for col, wd, grow in ((K.INK, 26, 6), ((230, 30, 30), 16, 0)):
        d.line((ax0, ay0, ax1 - 30 * np.cos(ang), ay1 - 30 * np.sin(ang)), fill=col, width=wd)
        hx = [(px + grow * np.cos(ang), py + grow * np.sin(ang)) for px, py in head]
        d.polygon(hx, fill=col)
    K.grain(img).save(out / "thumb.jpg", quality=95)
    print(out / "thumb.jpg")


def split_layout(script, out):
    """Two halves, THEN | NOW or WORLD | USA (11 Nov 2026: Hidden America's 1.5M "What REALLY Killed the American Brick
    House?" and 1.1M "Why Americans Don't Dry Clothes Outside" covers): thumb-plane.png left, thumb-right.png right.
    "left_label"/"right_label" in big caps at the top of each half; with "text" the headline runs across the top
    instead and the labels sit on plaques at the bottom."""
    th = script["thumbnail"]
    left = Image.open(plane(out)).convert("RGB")
    right = Image.open(out / "thumb-right.png").convert("RGB") if (out / "thumb-right.png").exists() else left
    img = Image.new("RGB", (W, H), K.INK)
    img.paste(cover(left, W // 2, H), (0, 0))
    img.paste(cover(right, W - W // 2, H), (W // 2, 0))
    d = ImageDraw.Draw(img)
    d.line((W // 2, 0, W // 2, H), fill=K.INK, width=10)
    labels = [th.get("left_label") or "", th.get("right_label") or ""]
    if th.get("text"):
        shade = Image.new("L", (W, H))
        sd = ImageDraw.Draw(shade)
        for y in range(H):
            sd.line((0, y, W, y), fill=int(190 * max(0.0, 1 - y / (H * 0.36)) ** 1.6))
        img.paste(Image.new("RGB", (W, H), K.INK), mask=shade)
        d = ImageDraw.Draw(img)
        words = th["text"].replace("|", " ").split()
        f = K.display(150)
        sp = lambda f: d.textlength(" ", font=f)
        total = lambda f: sum(d.textlength(w.replace("*", "").upper(), font=f) for w in words) + sp(f) * (len(words) - 1)
        while total(f) > W - 80 and f.size > 70:
            f = K.display(f.size - 6)
        x, y = (W - total(f)) / 2, 30 + f.size * 0.55
        for w in words:
            t = w.replace("*", "").upper()
            d.text((x, y), t, font=f, anchor="lm", fill=K.YEL if "*" in w else K.BONE, stroke_width=10, stroke_fill=K.INK)
            x += d.textlength(t, font=f) + sp(f)
        f = K.display(64)
        for k, lab in enumerate(labels):
            if lab:
                cx = W // 4 + k * (W // 2)
                tw = d.textlength(lab.upper(), font=f)
                d.rounded_rectangle((cx - tw / 2 - 28, H - 120, cx + tw / 2 + 28, H - 40), 14, fill=K.INK, outline=K.YEL, width=5)
                d.text((cx, H - 80), lab.upper(), font=f, anchor="mm", fill=K.BONE)
    else:
        f = K.display(150)
        for k, lab in enumerate(labels):
            if lab:
                g = f
                while d.textlength(lab.upper(), font=g) > W // 2 - 60 and g.size > 70:
                    g = K.display(g.size - 6)
                d.text((W // 4 + k * (W // 2), 40 + g.size * 0.5), lab.upper(), font=g, anchor="mm", fill=K.BONE,
                       stroke_width=10, stroke_fill=K.INK)
    K.grain(img).save(out / "thumb.jpg", quality=95)
    print(out / "thumb.jpg")


def short_cover(script, out):
    """Shorts cover 1080x1920 (owner, 29 Oct: "shocking and surprising, put a question in the viewer's
    brain"). After Zack D. Films' winners: one strange, bright picture fills the frame; ours adds the
    question in heavy caps in the top safe zone (the Shorts UI covers the bottom and right), the *key*
    word in a yellow box, and our tag. script["cover_shot"] picks the painting (default: the first)."""
    from PIL import ImageEnhance
    import re
    CW, CH = 1080, 1920
    n = int(script.get("cover_shot") or 1)
    own = out / "cover.png"  # script["cover"]["prompt"]: painted for the cover alone (31 Oct)
    img = cover(Image.open(own if own.exists() else out / f"shot-{n:02d}.png").convert("RGB"), CW, CH)
    drop = float(script.get("cover_drop") or 0)  # lower the painting so the words don't hide a head (owner, 7 Nov
    if drop:  # 2026: Brahma ji's face sat under the text); the gap above is the same picture, blurred
        bg = img.filter(ImageFilter.GaussianBlur(40))
        bg.paste(img.resize((int(CW * (1 - drop)), int(CH * (1 - drop))), Image.LANCZOS), (int(CW * drop / 2), int(CH * drop)))
        img = bg
    img = ImageEnhance.Contrast(ImageEnhance.Color(img).enhance(1.25)).enhance(1.12)
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2))
    shade = Image.new("L", (CW, CH))
    sd = ImageDraw.Draw(shade)
    for y in range(CH):  # dark at the top for the words, a light vignette at the bottom
        top = max(0.0, 1 - y / (CH * 0.40)) ** 1.5
        bottom = max(0.0, (y - CH * 0.82) / (CH * 0.18)) ** 1.5
        sd.line((0, y, CW, y), fill=int(215 * top + 140 * bottom))
    img.paste(Image.new("RGB", (CW, CH), K.INK), mask=shade)
    d = ImageDraw.Draw(img)
    text = re.sub(r"[^\w\s?!'’*.,:…\u0900-\u097F-]", "", script.get("cover_text") or script.get("hook_text") or script["title"]).strip().upper()
    if "*" not in text:  # no marked key word: the last word of the question
        ws = text.split()
        ws[-1] = "*" + ws[-1]
        text = " ".join(ws)
    words, lines, f = text.split(), [], K.display(150)
    width = lambda s: d.textlength(s.replace("*", ""), font=f)
    while True:
        lines = []
        for w in words:
            if lines and width(lines[-1] + " " + w) < CW * 0.86:
                lines[-1] += " " + w
            else:
                lines.append(w)
        if len(lines) <= 3 or f.size <= 96:
            break
        f = K.display(f.size - 8)
    y = 230
    for ln in lines:
        x = (CW - width(ln)) / 2
        for w in ln.split():
            t = w.replace("*", "")
            tw = d.textlength(t, font=f)
            if w.startswith("*"):
                bb = d.textbbox((x, y), t, font=f, anchor="lm")  # the real ink: Devanagari vowel signs rise above the caps height
                d.rectangle((x - 14, min(y - f.size * 0.56, bb[1] - 12), x + tw + 14, max(y + f.size * 0.52, bb[3] + 12)), fill=K.YEL)
                d.text((x, y), t, font=f, anchor="lm", fill=K.INK)
            else:
                d.text((x, y), t, font=f, anchor="lm", fill=K.BONE, stroke_width=10, stroke_fill=K.INK)
            x += tw + d.textlength(" ", font=f)
        y += f.size * 1.08
    # the brand mark on a dark pill: on a bright painting its yellow last word vanished (31 Oct QC: "THE HIDDEN WH")
    a, b = K.B.get("wordmark") or ["THE HIDDEN ", "WHY"]
    mw = d.textlength(a + b, font=K.display(44))
    pill = Image.new("L", (CW, CH), 0)
    ImageDraw.Draw(pill).rounded_rectangle((CW / 2 - mw / 2 - 28, CH - 330 - 38, CW / 2 + mw / 2 + 28, CH - 330 + 38), 38, fill=190)
    img.paste(Image.new("RGB", (CW, CH), K.INK), mask=pill)
    d = ImageDraw.Draw(img)
    K.wordmark(d, CW / 2, CH - 330, 44, anchor="mm")
    K.grain(img).save(out / "thumb.jpg", quality=95)
    print(out / "thumb.jpg")


RANKS = {5: "पाँच", 4: "चार", 3: "तीन", 2: "दो", 1: "एक"}


def ranking_cover(script, out):
    """Ranking Shorts cover (owner, 2 Nov 2026: "make the best thumbnail for the ranking"): the countdown's
    #5-#2 as numbered portraits in a row, #1 hidden as a big dark silhouette with a "?" (watch to the end to see
    it), the question on top. Ranked shots are found by their "नंबर पाँच:" … lines."""
    from PIL import ImageEnhance
    import re
    CW, CH = 1080, 1920
    shots = [s for sec in script["sections"] for s in sec.get("shots") or []]
    rank_shot = {}
    for r, word in RANKS.items():
        i = next((i for i, s in enumerate(shots) if f"नंबर {word}" in s["vo"]), None)
        if i is not None and (out / f"shot-{i + 1:02d}.png").exists():
            rank_shot[r] = out / f"shot-{i + 1:02d}.png"
    if len(rank_shot) < 5:
        return short_cover(script, out)
    one = Image.open(rank_shot[1]).convert("RGB")
    img = cover(one, CW, CH).filter(ImageFilter.GaussianBlur(28))
    img = ImageEnhance.Brightness(img).enhance(0.35)
    d = ImageDraw.Draw(img)
    # the question on top
    text = re.sub(r"[^\w\s?!*ऀ-ॿ-]", "", script.get("cover_text") or script["title"]).strip()
    f = K.display(118)
    words = text.split()
    lines = [""]
    for w in words:
        if lines[-1] and d.textlength((lines[-1] + " " + w).replace("*", ""), font=f) > CW * 0.88:
            lines.append(w)
        else:
            lines[-1] = (lines[-1] + " " + w).strip()
    y = 200
    hot = False  # inside a *marked phrase* (it can span words: "*नंबर एक*"): one yellow box
    for ln in lines[:2]:
        x = (CW - d.textlength(ln.replace("*", ""), font=f)) / 2
        runs = []  # (text, marked) runs of consecutive words
        for w in ln.split():
            start, end = w.startswith("*"), w.endswith("*") and len(w) > 1
            marked = hot or start
            hot = (hot or start) and not end
            t = w.replace("*", "")
            if runs and runs[-1][1] == marked:
                runs[-1] = (runs[-1][0] + " " + t, marked)
            else:
                runs.append((t, marked))
        for t, marked in runs:
            tw = d.textlength(t, font=f)
            if marked:
                bb = d.textbbox((x, y), t, font=f, anchor="lm")
                d.rectangle((x - 12, bb[1] - 10, x + tw + 12, bb[3] + 10), fill=K.YEL)
                d.text((x, y), t, font=f, anchor="lm", fill=K.INK)
            else:
                d.text((x, y), t, font=f, anchor="lm", fill=K.BONE, stroke_width=9, stroke_fill=K.INK)
            x += tw + d.textlength(" ", font=f)
        y += f.size * 1.15
    # #5..#2: a row of numbered portraits
    tw_, th_, gap, top = 236, 330, 12, int(y) + 20
    x0 = (CW - (4 * tw_ + 3 * gap)) / 2
    for k, r in enumerate((5, 4, 3, 2)):
        tile = cover(Image.open(rank_shot[r]).convert("RGB"), tw_, th_)
        tile = ImageEnhance.Contrast(ImageEnhance.Color(tile).enhance(1.2)).enhance(1.1)
        x = int(x0 + k * (tw_ + gap))
        mask = Image.new("L", (tw_, th_), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, tw_, th_), 26, fill=255)
        img.paste(tile, (x, top), mask)
        d.rounded_rectangle((x, top, x + tw_, top + th_), 26, outline=K.YEL, width=5)
        d.ellipse((x + 10, top + 10, x + 82, top + 82), fill=K.RED, outline=K.INK, width=4)
        d.text((x + 46, top + 48), str(r), font=K.display(52), fill=K.BONE, anchor="mm")
    # #1: the big mystery
    by, bw, bh = top + th_ + 40, 760, 620
    bx = (CW - bw) // 2
    big = cover(one, bw, bh)
    big = ImageEnhance.Brightness(ImageEnhance.Color(big).enhance(0.2)).enhance(0.18)  # a silhouette
    mask = Image.new("L", (bw, bh), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, bw, bh), 40, fill=255)
    img.paste(big, (bx, by), mask)
    d.rounded_rectangle((bx, by, bx + bw, by + bh), 40, outline=K.YEL, width=8)
    d.text((CW / 2, by + bh / 2 + 10), "?", font=K.display(420), fill=K.YEL, anchor="mm", stroke_width=12, stroke_fill=K.INK)
    d.rounded_rectangle((bx - 20, by - 40, bx + 230, by + 60), 30, fill=K.RED, outline=K.INK, width=5)
    d.text((bx + 105, by + 8), "नंबर 1", font=K.display(64), fill=K.BONE, anchor="mm")
    K.grain(img).save(out / "thumb.jpg", quality=95)
    print(out / "thumb.jpg")


def main(script_path, out_dir):
    script = json.loads(Path(script_path).read_text())
    out = Path(out_dir)
    picked = Path(script_path).parent / "cover.png"  # the owner's pick from the dk-covers notebook wins (31 Oct)
    if picked.exists():
        out.mkdir(parents=True, exist_ok=True)
        (out / "cover.png").write_bytes(picked.read_bytes())
    if script.get("format") == "short":
        return ranking_cover(script, out) if script.get("series") == "ranking" else short_cover(script, out)
    if (script.get("thumbnail") or {}).get("layout") == "ll":
        return ll_layout(script, out)
    if (script.get("thumbnail") or {}).get("layout") == "epic":
        return epic_layout(script, out)
    if (script.get("thumbnail") or {}).get("layout") == "face":
        return face_layout(script, out)
    if (script.get("thumbnail") or {}).get("layout") == "hero":
        return hero_layout(script, out)
    if (script.get("thumbnail") or {}).get("layout") == "split":
        return split_layout(script, out)
    # not named plane: that shadowed plane() and every default-layout long-form failed (11 Nov 2026, gk-23)
    base = cover(Image.open(plane(out)).convert("RGB"), W, H)
    img = base.copy()
    # darken the left for the words
    shade = Image.new("L", (W, H))
    sd = ImageDraw.Draw(shade)
    for x in range(W):
        sd.line((x, 0, x, H), fill=int(225 * max(0.0, 1 - x / (W * 0.55)) ** 1.3))
    img.paste(Image.new("RGB", (W, H), K.INK), mask=shade)
    # zoom bubble: the window close-up in a circle, white rim + red ring, soft shadow
    r, cx, cy = 165, 1030, 215
    th = script.get("thumbnail") or {}
    if th.get("zoom_diagram"):  # numbers/labels can't be painted: the bubble shows a code-drawn close-up
        from diagram import DIAGRAMS
        dg = DIAGRAMS[th["zoom_diagram"]]()
        zx, zy, zr = th.get("zoom_crop", (960, 540, 330))
        zoom = cover(dg.crop((zx - zr, zy - zr, zx + zr, zy + zr)), 2 * r, 2 * r)
    elif (out / "thumb-zoom.png").exists():  # FLUX paints no thumb-zoom.png: no bubble then
        zoom = cover(Image.open(out / "thumb-zoom.png").convert("RGB"), 2 * r, 2 * r)
    else:
        zoom = None
    d = ImageDraw.Draw(img)
    if zoom is not None:
        m = Image.new("L", (2 * r, 2 * r), 0)
        ImageDraw.Draw(m).ellipse((0, 0, 2 * r, 2 * r), fill=255)
        sh = Image.new("L", (W, H), 0)
        ImageDraw.Draw(sh).ellipse((cx - r + 10, cy - r + 16, cx + r + 10, cy + r + 16), fill=190)
        img.paste((0, 0, 0), mask=sh.filter(ImageFilter.GaussianBlur(18)))
        img.paste(zoom, (cx - r, cy - r), m)
        d = ImageDraw.Draw(img)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=K.BONE, width=10)
        d.ellipse((cx - r - 9, cy - r - 9, cx + r + 9, cy + r + 9), outline=K.RED, width=9)
        # arrow from the words toward the bubble
        arrow(d, (560, 300), (cx - r - 22, cy + 30))
    # words (brand style: yellow Anton with ink stroke, sting word in a red box)
    lines = [t.strip() for t in script["thumbnail"]["text"].split("|")]
    size = 150 if len(lines) <= 2 else 120
    x, y = 56, (H - len(lines) * size * 1.02) / 2 + size * 0.5 + 40
    for t in lines:
        plain, _, boxed = t.upper().partition("*")
        boxed = boxed.replace("*", "")  # "*WORD*" and "*WORD" both mean: WORD in the red box
        f = K.display(size)
        while d.textlength(plain + boxed, font=f) + (28 if boxed else 0) > W * 0.46 and f.size > 70:
            f = K.display(f.size - 6)
        if plain:
            d.text((x, y), plain, font=f, anchor="lm", fill=K.YEL, stroke_width=8, stroke_fill=K.INK)
        if boxed:
            bx = x + d.textlength(plain, font=f) + (14 if plain else 0)
            w = d.textlength(boxed, font=f)
            d.rectangle((bx - 14, y - f.size * 0.56, bx + w + 14, y + f.size * 0.5), fill=K.RED)
            d.text((bx, y), boxed, font=f, anchor="lm", fill=K.BONE)
        y += f.size * 1.04
    K.grain(img).save(out / "thumb.jpg", quality=95)
    print(out / "thumb.jpg")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
