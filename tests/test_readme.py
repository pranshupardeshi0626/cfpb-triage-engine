"""Keep the README's published results equal to the measured ones."""

import json
from pathlib import Path

import pytest
from scripts.build_readme_images import THEMES, draw

METRICS = json.loads(Path("reports/test_metrics.json").read_text(encoding="utf-8"))
README = Path("README.md").read_text(encoding="utf-8")


def test_readme_results_match_the_report():
    auto, sure = METRICS["app_auto_coverage"], METRICS["auto_coverage"]
    expected = [
        f"| **{METRICS['app_auto_accuracy']:.1%}** | **{auto:.0%}** | {METRICS['accuracy']:.1%} "
        f"| {len(METRICS['per_class'])} |",
        f"unsure ({1 - sure:.0%})",
        f"from {METRICS['accuracy']:.1%} to {METRICS['auto_accuracy']:.1%}",
        f"lawyer ({sure - auto:.0%})",
        f"measured on {METRICS['rows']:,} complaints",
        f"Macro-F1 on the test set is {METRICS['macro_f1']:.3f}",
    ]
    assert [text for text in expected if text not in README] == []


@pytest.mark.parametrize("theme", THEMES)
def test_readme_graphic_matches_the_report(theme):
    svg = Path(f"docs/images/routing-{theme}.svg").read_text(encoding="utf-8")
    assert svg == draw(METRICS, theme)
    label = svg.split('aria-label="')[1].split('"')[0]
    assert f'alt="{label}"' in README
