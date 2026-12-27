"""Draws the charts of README.md and BLOG.md as SVG files, without any library. The numbers are those of results/RESULTS.md.
    python3 tools/charts.py"""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "charts"
INK, SOFT, GRID, BLUE, ORANGE, GREEN = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#00b894"
FONT = "font-family='Helvetica, Arial, sans-serif'"


def text(x, y, s, size=14, color=INK, anchor="start", weight="normal"):
    return f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='{size}' font-weight='{weight}' fill='{color}' text-anchor='{anchor}'>{s}</text>"


def bar(x, y, width, height, color):
    r = 4  # only the end of the bar is round
    return f"<path d='M{x} {y}h{width - r:.1f}a{r} {r} 0 0 1 {r} {r}v{height - 2 * r}a{r} {r} 0 0 1 -{r} {r}h-{width - r:.1f}z' fill='{color}'/>"


def chart(name, title, subtitle, groups, legend, note):
    """groups: [(heading or None, [(label, value, color)])], values from 0 to 100"""
    left, plot, size, y = 250, 470, 22, 112 if legend else 84
    body, top = [], y - 6
    for heading, rows in groups:
        if heading:
            body.append(text(24, y + 14, heading, 14, INK, weight="bold")); y += 26
        for label, value, color in rows:
            body += [text(left - 12, y + 16, label, 14, INK, "end"), bar(left, y, plot * value / 100, size, color),
                     text(left + plot * value / 100 + 8, y + 16, f"{value:.1f}", 14, INK, weight="bold")]
            y += size + 8
        y += 12
    grid = [f"<line x1='{left + plot * t / 100}' x2='{left + plot * t / 100}' y1='{top}' y2='{y - 8}' stroke='{GRID}'/>"
            + text(left + plot * t / 100, y + 8, str(t), 12, SOFT, "middle") for t in (0, 25, 50, 75, 100)]
    head, x = [text(24, 34, title, 19, INK, weight="bold"), text(24, 58, subtitle, 13, SOFT)], 24
    for label, color in legend:
        head += [f"<rect x='{x}' y='78' width='12' height='12' rx='2' fill='{color}'/>", text(x + 18, 89, label, 13, INK)]
        x += 40 + 7.2 * len(label)
    height = y + 48
    svg = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 800 {height}' width='800' height='{height}' role='img' aria-label='{title}'>",
           f"<rect width='800' height='{height}' fill='#ffffff'/>", *head, *grid, *body, text(24, y + 32, note, 12, SOFT), "</svg>"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.svg").write_text("\n".join(svg) + "\n")


chart("learn", "A few marked examples come close to a large language model",
      "Ten yes/no questions on customer texts. Mean F1 in percent, higher is better.",
      [(None, [("learn, 50 examples", 76.0, BLUE), ("learn, 200 examples", 86.7, BLUE), ("learn, 1,000 examples", 90.4, BLUE),
               ("hosted LLM, reads every row", 89.8, ORANGE)])],
      [("the method of vai.learn, on a CPU", BLUE), ("hosted LLM, no examples", ORANGE)],
      "Public data: Banking77, ABCD, CFPB. Examples chosen in rounds, as vai.suggest does. Measured with the same method in Python.")
chart("rerank", "Search by meaning in three languages",
      "Search in 488 passages, 150 questions per language. nDCG@10 in percent, higher is better.",
      [(name, [("embed", a, "#9cc3f2"), ("embed, then rerank", b, BLUE)]) for name, a, b in (("English", 96.3, 97.8), ("Hebrew", 87.1, 92.8), ("Arabic", 83.7, 94.2))],
      [], "Public data: Belebele. Everything in SQL: embed, the 20 most similar passages, rerank.")
chart("categories", "The right category, with and without examples",
      "Five sets of short texts, 8 or 10 categories, 200 texts each. Percent right, higher is better.",
      [(name, [("learn, 20 examples each", a, BLUE), ("classify, no examples", b, GREEN)]) for name, a, b in
       (("Bank messages, English", 97.0, 91.0), ("Shop chats, English", 99.0, 90.0), ("Voice commands, English", 91.5, 87.5), ("Voice commands, Hebrew", 87.5, 84.0),
        ("Voice commands, Arabic", 88.0, 76.5))],
      [("vai.learn and vai.category", BLUE), ("vai.classify", GREEN)], "Public data: Banking77, ABCD, MASSIVE. Everything in SQL.")
