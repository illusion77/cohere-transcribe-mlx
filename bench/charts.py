"""Draw the README charts (light and dark SVG) from scores.json (score.py).

usage: python charts.py <fonts dir> [out dir]
The fonts dir holds InstrumentSerif-Regular.ttf, Inter[opsz,wght].ttf and JetBrainsMono[wght].ttf (Google Fonts,
SIL OFL 1.1); each SVG embeds the subset it uses, so it renders the same everywhere.
"""
import base64, io, json, math, os, sys
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "assets")
SCORES = json.load(open(os.path.join(HERE, "scores.json")))
ENGINES = [  # label, runtime and weights
    ("ours", "cohere-transcribe-mlx", "MLX · 8-bit · this repo"),
    ("crisp", "CrispASR", "ggml Metal · Q8_0"),
    ("rs", "cohere_transcribe_rs", "MLX · BF16"),
    ("tcpp", "transcribe.cpp", "ggml Metal · Q8_0"),
    ("mlxaudio", "mlx-audio", "MLX · 8-bit"),
    ("antirez", "cohere-asr.c", "Metal · BF16"),
]
SPEED = [("ted", "Long-form English", "TED-LIUM · 11 talks · 2.5 h"),
         ("zh", "Long-form Mandarin", "FLEURS · 12 files · 1.0 h"),
         ("lsc", "Short clips", "LibriSpeech clean · 2,620 · 5.4 h")]
ACCURACY = [("ted", "TED-LIUM", "long-form · WER"), ("lsc", "LibriSpeech", "test-clean · WER"),
            ("lso", "LibriSpeech", "test-other · WER"), ("zh", "FLEURS Mandarin", "long-form · CER")]

THEMES = {
    "light": dict(bg="#ffffff", border="#e4e4e7", ink="#18181b", ink2="#52525b", ink3="#71717a", track="#f1f2f4",
                  ours="#257de0", other="#a9bad0", whisker="#3f3f46", badge="#f1f2f4"),
    "dark": dict(bg="#0e0f11", border="#26272b", ink="#f2f2f3", ink2="#a1a1aa", ink3="#80808a", track="#1b1c20",
                 ours="#338ced", other="#2f4b70", whisker="#d4d4d8", badge="#1f2024"),
}
W, PAD, NAME_W, ROW_H = 880, 32, 236, 50
SERIF, SANS, MONO = "'Instrument Serif'", "'Inter'", "'JetBrains Mono'"


def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def font_face(family, path, text, weight=None):
    f = TTFont(path)
    if "fvar" in f:
        axes = {a.axisTag for a in f["fvar"].axes}
        f = instancer.instantiateVariableFont(f, {k: v for k, v in (("wght", weight or 400), ("opsz", 14)) if k in axes})
    opts = subset.Options()
    opts.flavor, opts.layout_features = "woff2", ["kern", "liga", "tnum"]
    sub = subset.Subsetter(opts)
    sub.populate(text=text)
    sub.subset(f)
    buf = io.BytesIO()
    f.flavor = "woff2"
    f.save(buf)
    data = base64.b64encode(buf.getvalue()).decode()
    return (f"@font-face{{font-family:{family};font-weight:{weight or 400};"
            f"src:url(data:font/woff2;base64,{data}) format('woff2')}}")


class Svg:
    def __init__(self):
        self.parts, self.text = [], {"serif": "", "sans": "", "sansb": "", "mono": ""}

    def t(self, x, y, s, size, fill, font="sans", anchor="start", weight=None, spacing=None, num=False):
        key = "sansb" if font == "sans" and weight else font
        self.text[key] += str(s)
        fam = {"serif": SERIF, "sans": SANS, "mono": MONO}[font]
        extra = (f' font-weight="{weight}"' if weight else "") + (f' letter-spacing="{spacing}"' if spacing else "")
        extra += ' style="font-variant-numeric:tabular-nums"' if num else ""
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" fill="{fill}" '
                          f'text-anchor="{anchor}"{extra}>{esc(s)}</text>')

    def r(self, x, y, w, h, fill, rx=0):
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"/>')

    def line(self, x1, y1, x2, y2, stroke, width=1):
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                          f'stroke-width="{width}"/>')

    def render(self, h, c):
        css = "".join([
            font_face(SERIF, os.path.join(FONTS, "InstrumentSerif-Regular.ttf"), self.text["serif"] or " "),
            font_face(SANS, os.path.join(FONTS, "Inter[opsz,wght].ttf"), self.text["sans"] + " ", 400),
            font_face(SANS, os.path.join(FONTS, "Inter[opsz,wght].ttf"), self.text["sansb"] + " ", 600),
            font_face(MONO, os.path.join(FONTS, "JetBrainsMono[wght].ttf"), self.text["mono"] or " "),
        ])
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}">'
                f'<style>{css}</style>'
                f'<rect x="0.5" y="0.5" width="{W - 1}" height="{h - 1}" rx="14" fill="{c["bg"]}" stroke="{c["border"]}"/>'
                + "".join(self.parts) + "</svg>")


def table(c, eyebrow, title, subtitle, columns, value, fmt, note, higher_better, ranked):
    """Rows = engines, one column per test set: the value, a bar from zero and, for several runs, their range.
    columns: (set, heading, sub-heading); value(engine, set) -> list of runs, or None."""
    rows = list(ENGINES)
    if ranked:  # fastest first, by the geometric mean over the columns
        gm = lambda e: math.prod(max(value(e[0], s) or [1e-9]) for s, _, _ in columns) ** (1 / len(columns))
        rows.sort(key=gm, reverse=True)
    g = Svg()
    g.t(PAD, 44, eyebrow.upper(), 11, c["ink3"], font="mono", spacing=1.6)
    g.t(PAD, 82, title, 34, c["ink"], font="serif")
    g.t(PAD, 108, subtitle, 13, c["ink2"])
    top = 150
    col_w = (W - 2 * PAD - NAME_W) / len(columns)
    g.t(PAD, top, "ENGINE", 10.5, c["ink3"], font="mono", spacing=1.4)
    for k, (_, head, sub) in enumerate(columns):
        x = PAD + NAME_W + k * col_w
        g.t(x, top, head.upper(), 10.5, c["ink3"], font="mono", spacing=1.4)
        g.t(x, top + 17, sub, 11.5, c["ink2"])
    y0 = top + 34
    name_x = PAD + 34 if ranked else PAD
    for i, (eid, name, sub) in enumerate(rows):
        y = y0 + i * ROW_H
        ours = eid == "ours"
        if ranked:
            g.r(PAD, y + 10, 22, 22, c["ours"] if ours else c["badge"], rx=6)
            g.t(PAD + 11, y + 25.5, i + 1, 12, "#ffffff" if ours else c["ink2"], anchor="middle",
                weight=600 if ours else None)
        g.t(name_x, y + 21, name, 14.5, c["ink"], weight=600 if ours else None)
        g.t(name_x, y + 38, sub, 11.5, c["ink3"])
        for k, (s, _, _) in enumerate(columns):
            x = PAD + NAME_W + k * col_w
            v = value(eid, s)
            if not v:
                g.t(x, y + 26, "—", 13, c["ink3"])
                continue
            lo, hi = min(v), max(v)
            top_v = max(max(value(e, s) or [0]) for e, _, _ in ENGINES)
            shown = hi if higher_better else lo
            bx, bw = x + 58, col_w - 58 - 22
            g.t(x, y + 26, fmt(shown), 13.5, c["ink"], weight=600 if ours else None, num=True)
            g.r(bx, y + 17, bw, 8, c["track"], rx=4)
            g.r(bx, y + 17, bw * shown / top_v, 8, c["ours"] if ours else c["other"], rx=4)
            if hi != lo:  # the range of the runs
                a, b = bx + bw * lo / top_v, bx + bw * hi / top_v
                g.line(a, y + 21, b, y + 21, c["whisker"], 1.2)
                g.line(a, y + 16.5, a, y + 25.5, c["whisker"], 1.2)
                g.line(b, y + 16.5, b, y + 25.5, c["whisker"], 1.2)
    h = y0 + len(rows) * ROW_H + 30
    for j, line in enumerate(note):
        g.t(PAD, h + j * 17, line, 11.5, c["ink3"])
    h += len(note) * 17 + 18
    return g.render(h, c)


def main():
    os.makedirs(OUT, exist_ok=True)
    get = lambda key: lambda e, s: (lambda v: v if isinstance(v, list) else [v])(SCORES[e][s][key]) \
        if s in SCORES.get(e, {}) else None
    for mode, c in THEMES.items():
        svg = table(c, "One Apple M3 Max · same model", "Transcription speed",
                    "Audio duration ÷ wall time, model load included. Higher is better.",
                    SPEED, get("speed"), lambda v: f"{v:.0f}×",
                    ["One engine at a time, language given, no timestamps. Bars: the better of two runs; whiskers span",
                     "both. Ranked by the geometric mean of the three."], True, True)
        open(os.path.join(OUT, f"speed-{mode}.svg"), "w").write(svg)
        svg = table(c, "Same audio · same normalisation", "Accuracy",
                    "Word error rate (English), character error rate (Mandarin). Lower is better.",
                    ACCURACY, get("error"), lambda v: f"{v:.2f}%",
                    ["BF16: the original weights. 8-bit and Q8_0: quantised copies of them."], False, False)
        open(os.path.join(OUT, f"accuracy-{mode}.svg"), "w").write(svg)


if __name__ == "__main__":
    main()
