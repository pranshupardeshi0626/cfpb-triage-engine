"""Draw the README results graphic from reports/test_metrics.json, so it can't drift from it."""

import json
from pathlib import Path

REPORT = Path("reports/test_metrics.json")
OUTPUT_DIR = Path("docs/images")
FONT = "-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
# text, muted text, right team, wrong team, person
THEMES = {
    "light": ("#1f2328", "#59636e", "#257de0", "#e8590c", "#8a94a3"),
    "dark": ("#f0f6fc", "#9198a1", "#338ced", "#e8590c", "#7d8896"),
}


def shares(metrics: dict) -> dict[str, float]:
    """Return what happens to complaints under the app's full routing rule, in percent."""
    auto, accuracy = metrics["app_auto_coverage"], metrics["app_auto_accuracy"]
    return {
        "right": 100 * auto * accuracy,
        "wrong": 100 * auto * (1 - accuracy),
        "unsure": 100 * (1 - metrics["auto_coverage"]),
        "risk": 100 * (metrics["auto_coverage"] - auto),
    }


def draw(metrics: dict, theme: str) -> str:
    """Return the graphic as SVG: 100 squares and a labeled count for each outcome."""
    ink, soft, blue, orange, gray = THEMES[theme]
    share = shares(metrics)
    right, wrong = round(share["right"]), round(share["wrong"])
    person = 100 - right - wrong
    label = f"Of 100 complaints, {right} go to the right team automatically, {person} go to a person, and {wrong} go to the wrong team."
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 330" role="img" '
        f'aria-label="{label}" font-family="{FONT}">',
        f'<text x="20" y="36" font-size="22" font-weight="600" fill="{ink}">'
        "What happens to 100 new complaints</text>",
    ]
    for i in range(100):
        color = blue if i < right else gray if i < right + person else orange
        x, y = 20 + i % 10 * 24, 60 + i // 10 * 24
        out.append(f'<rect x="{x}" y="{y}" width="20" height="20" rx="4" fill="{color}"/>')
    rows = (
        (60, right, blue, "go to the right team", "Automatically, with no manual sorting"),
        (142, person, gray, "go to a person", "Unsure, or the text mentions a risk such as fraud"),
        (224, wrong, orange, "go to the wrong team", "Confident, but incorrect"),
    )
    for y, count, color, title, note in rows:
        out += [
            f'<rect x="310" y="{y}" width="6" height="58" rx="3" fill="{color}"/>',
            f'<text x="392" y="{y + 43}" font-size="42" font-weight="700" text-anchor="end" '
            f'fill="{ink}">{count}</text>',
            f'<text x="412" y="{y + 25}" font-size="20" font-weight="600" fill="{ink}">{title}</text>',
            f'<text x="412" y="{y + 49}" font-size="16" fill="{soft}">{note}</text>',
        ]
    exact = (
        f"{share['right']:.1f}%, {share['unsure'] + share['risk']:.1f}% and {share['wrong']:.1f}%"
    )
    out.append(
        f'<text x="20" y="320" font-size="13" fill="{soft}">Exact shares: {exact} of '
        f"{metrics['rows']:,} complaints from July 2026, none used for training or tuning.</text></svg>"
    )
    return "\n".join(out) + "\n"


def main() -> None:
    """Write the light and dark versions."""
    metrics = json.loads(REPORT.read_text(encoding="utf-8"))
    for theme in THEMES:
        path = OUTPUT_DIR / f"routing-{theme}.svg"
        path.write_text(draw(metrics, theme), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
