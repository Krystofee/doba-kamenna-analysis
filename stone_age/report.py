"""
Stone Age – HTML tournament report generator.

Produces a self-contained HTML file with:
  - Overall ranking table
  - Head-to-head heatmap matrix
  - Per-matchup score progression charts (Chart.js)
  - Strategy VP breakdown profiles
"""
from __future__ import annotations

import html
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from stone_age.engine import GameResult


def generate_report(
    strategies: List[str],
    h2h: Dict[Tuple[str, str], int],       # (winner, loser) → win count
    h2h_games: int,                          # games per matchup
    matchup_samples: Dict[Tuple[str, str], List[GameResult]],  # sample games per pair
    leaderboards: Dict[str, Dict[str, Any]],  # format → {strat → stats}
    overall: Dict[str, Dict[str, float]],     # strat → {combined, 1v1, 3p, 4p, avg_vp}
    output_path: str = "report.html",
) -> str:
    """Generate and write a self-contained HTML report."""

    sections = [
        _section_overall(strategies, overall),
        _section_h2h_matrix(strategies, h2h, h2h_games),
        _section_format_leaderboards(leaderboards),
        _section_strategy_profiles(strategies, h2h, h2h_games, overall),
        _section_matchup_charts(strategies, matchup_samples),
    ]

    body = "\n".join(sections)
    page = _html_page(body, strategies, matchup_samples)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(page)
    return output_path


# ─── Page template ────────────────────────────────────────────────────────────

def _html_page(body: str, strategies: List[str], samples: dict) -> str:
    chart_data = _build_chart_data(samples)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Stone Age Tournament Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
:root {{
  --bg: #0f172a; --surface: #1e293b; --surface2: #334155;
  --text: #e2e8f0; --text2: #94a3b8; --accent: #38bdf8;
  --green: #4ade80; --red: #f87171; --yellow: #fbbf24; --purple: #a78bfa;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: 'Inter', -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 2rem; line-height: 1.6; }}
h1 {{ font-size: 2rem; margin-bottom: 0.5rem; color: var(--accent); }}
h2 {{ font-size: 1.5rem; margin: 2.5rem 0 1rem; color: var(--text); border-bottom: 2px solid var(--surface2); padding-bottom: 0.5rem; }}
h3 {{ font-size: 1.1rem; margin: 1.5rem 0 0.5rem; color: var(--text2); }}
.subtitle {{ color: var(--text2); margin-bottom: 2rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
th, td {{ padding: 0.5rem 0.75rem; text-align: left; border-bottom: 1px solid var(--surface2); font-size: 0.875rem; }}
th {{ background: var(--surface); color: var(--text2); font-weight: 600; position: sticky; top: 0; }}
tr:hover {{ background: var(--surface); }}
.rank {{ font-weight: 700; color: var(--accent); width: 2rem; text-align: center; }}
.strat-name {{ font-weight: 600; white-space: nowrap; }}
.pct {{ font-variant-numeric: tabular-nums; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.badge {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 0.25rem; font-size: 0.75rem; font-weight: 600; }}
.badge-gold {{ background: #854d0e; color: #fbbf24; }}
.badge-silver {{ background: #374151; color: #d1d5db; }}
.badge-bronze {{ background: #78350f; color: #fdba74; }}
.matrix {{ font-size: 0.8rem; }}
.matrix th, .matrix td {{ text-align: center; padding: 0.4rem 0.5rem; white-space: nowrap; min-width: 4.5rem; }}
.matrix td.diag {{ background: var(--surface2); color: var(--text2); }}
.chart-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(500px, 1fr)); gap: 1.5rem; margin: 1rem 0; }}
.chart-card {{ background: var(--surface); border-radius: 0.5rem; padding: 1rem; }}
.chart-card h4 {{ font-size: 0.9rem; color: var(--text2); margin-bottom: 0.5rem; }}
.chart-card canvas {{ width: 100% !important; height: 250px !important; }}
.profile-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(350px, 1fr)); gap: 1rem; }}
.profile {{ background: var(--surface); border-radius: 0.5rem; padding: 1.25rem; }}
.profile h4 {{ font-size: 1rem; margin-bottom: 0.75rem; color: var(--accent); }}
.bar-row {{ display: flex; align-items: center; margin: 0.3rem 0; font-size: 0.8rem; }}
.bar-label {{ width: 120px; color: var(--text2); flex-shrink: 0; }}
.bar-track {{ flex: 1; height: 18px; background: var(--surface2); border-radius: 3px; overflow: hidden; position: relative; }}
.bar-fill {{ height: 100%; border-radius: 3px; transition: width 0.3s; display: flex; align-items: center; justify-content: flex-end; padding-right: 4px; font-size: 0.7rem; font-weight: 600; }}
.tabs {{ display: flex; gap: 0.5rem; margin: 1rem 0; flex-wrap: wrap; }}
.tab {{ padding: 0.4rem 1rem; border-radius: 0.375rem; cursor: pointer; background: var(--surface); color: var(--text2); border: 1px solid var(--surface2); font-size: 0.85rem; }}
.tab.active {{ background: var(--accent); color: var(--bg); border-color: var(--accent); font-weight: 600; }}
.tab-content {{ display: none; }}
.tab-content.active {{ display: block; }}
nav {{ position: sticky; top: 0; z-index: 10; background: var(--bg); padding: 0.75rem 0; border-bottom: 1px solid var(--surface2); margin-bottom: 1rem; }}
nav a {{ color: var(--accent); text-decoration: none; margin-right: 1.5rem; font-size: 0.9rem; }}
nav a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<h1>🪨 Stone Age Tournament Report</h1>
<p class="subtitle">Automated strategy evaluation &bull; {len(strategies)} strategies</p>
<nav>
  <a href="#overall">Overall</a>
  <a href="#h2h">Head-to-Head</a>
  <a href="#formats">By Format</a>
  <a href="#profiles">Profiles</a>
  <a href="#games">Games</a>
</nav>
{body}
<script>
const CHART_DATA = {json.dumps(chart_data)};
{_chart_js()}
</script>
</body>
</html>"""


# ─── Section: Overall ranking ─────────────────────────────────────────────────

def _section_overall(strategies, overall):
    ranked = sorted(strategies, key=lambda s: -overall.get(s, {}).get("combined", 0))
    rows = ""
    for i, s in enumerate(ranked):
        o = overall.get(s, {})
        badge = ""
        if i == 0: badge = '<span class="badge badge-gold">🥇</span>'
        elif i == 1: badge = '<span class="badge badge-silver">🥈</span>'
        elif i == 2: badge = '<span class="badge badge-bronze">🥉</span>'
        rows += f"""<tr>
          <td class="rank">{i+1}</td>
          <td class="strat-name">{_esc(s)} {badge}</td>
          <td class="num pct">{o.get('combined',0)*100:.1f}%</td>
          <td class="num pct">{o.get('1v1',0)*100:.1f}%</td>
          <td class="num pct">{o.get('3p',0)*100:.1f}%</td>
          <td class="num pct">{o.get('4p',0)*100:.1f}%</td>
          <td class="num">{o.get('avg_vp',0):.1f}</td>
        </tr>"""
    return f"""<section id="overall">
<h2>Overall Ranking</h2>
<table><thead><tr>
  <th>#</th><th>Strategy</th><th>Combined Win%</th><th>1v1</th><th>3P</th><th>4P</th><th>Avg VP</th>
</tr></thead><tbody>{rows}</tbody></table>
</section>"""


# ─── Section: H2H matrix ─────────────────────────────────────────────────────

def _section_h2h_matrix(strategies, h2h, games_per):
    ranked = sorted(strategies, key=lambda s: -sum(h2h.get((s, o), 0) for o in strategies if o != s))
    header = "<th></th>" + "".join(f"<th>{_short(s)}</th>" for s in ranked)
    rows = ""
    for s1 in ranked:
        cells = f'<td class="strat-name">{_short(s1)}</td>'
        for s2 in ranked:
            if s1 == s2:
                cells += '<td class="diag">—</td>'
            else:
                w = h2h.get((s1, s2), 0)
                total = w + h2h.get((s2, s1), 0)
                pct = w / total * 100 if total else 50
                color = _pct_color(pct)
                cells += f'<td style="background:{color};color:#fff;font-weight:600">{pct:.0f}%</td>'
        rows += f"<tr>{cells}</tr>"
    return f"""<section id="h2h">
<h2>Head-to-Head Matrix (1v1 Win Rates)</h2>
<table class="matrix"><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table>
</section>"""


# ─── Section: Format leaderboards ─────────────────────────────────────────────

def _section_format_leaderboards(leaderboards):
    parts = []
    for fmt_name, data in leaderboards.items():
        ranked = sorted(data.keys(), key=lambda s: -data[s].get("win_rate", 0))
        rows = ""
        for i, s in enumerate(ranked):
            d = data[s]
            rows += f"""<tr>
              <td class="rank">{i+1}</td>
              <td class="strat-name">{_esc(s)}</td>
              <td class="num pct">{d.get('win_rate',0)*100:.1f}%</td>
              <td class="num">{d.get('avg_score',0):.1f}</td>
              <td class="num">{d.get('games',0)}</td>
            </tr>"""
        parts.append(f"""<h3>{_esc(fmt_name)}</h3>
        <table><thead><tr><th>#</th><th>Strategy</th><th>Win%</th><th>Avg VP</th><th>Games</th></tr></thead>
        <tbody>{rows}</tbody></table>""")
    return f'<section id="formats"><h2>Leaderboards by Format</h2>{"".join(parts)}</section>'


# ─── Section: Strategy profiles ───────────────────────────────────────────────

def _section_strategy_profiles(strategies, h2h, h2h_games, overall):
    ranked = sorted(strategies, key=lambda s: -overall.get(s, {}).get("combined", 0))
    cards = []
    for s in ranked:
        o = overall.get(s, {})
        # H2H bar chart against each opponent
        bars = ""
        for opp in ranked:
            if opp == s:
                continue
            w = h2h.get((s, opp), 0)
            total = w + h2h.get((opp, s), 0)
            pct = w / total * 100 if total else 50
            color = _pct_color(pct)
            bars += f"""<div class="bar-row">
              <span class="bar-label">{_short(opp)}</span>
              <div class="bar-track"><div class="bar-fill" style="width:{pct}%;background:{color}">{pct:.0f}%</div></div>
            </div>"""
        cards.append(f"""<div class="profile">
          <h4>{_esc(s)}</h4>
          <div style="font-size:0.85rem;color:var(--text2);margin-bottom:0.75rem">
            Combined: <strong>{o.get('combined',0)*100:.1f}%</strong> &bull;
            Avg VP: <strong>{o.get('avg_vp',0):.1f}</strong>
          </div>
          {bars}
        </div>""")
    return f'<section id="profiles"><h2>Strategy Profiles</h2><div class="profile-grid">{"".join(cards)}</div></section>'


# ─── Section: Game charts ─────────────────────────────────────────────────────

def _section_matchup_charts(strategies, matchup_samples):
    cards = []
    for (s1, s2), games in sorted(matchup_samples.items()):
        for gi, game in enumerate(games[:3]):  # max 3 sample games per matchup
            chart_id = f"chart_{_slug(s1)}_{_slug(s2)}_{gi}"
            winner = game.strategy_names[game.winner]
            cards.append(f"""<div class="chart-card">
              <h4>{_esc(s1)} vs {_esc(s2)} — Game {gi+1}
                <span style="color:var(--green);font-size:0.8rem">Winner: {_esc(winner)} ({game.scores[game.winner]} VP)</span>
              </h4>
              <canvas id="{chart_id}"></canvas>
            </div>""")
    return f'<section id="games"><h2>Sample Game Progressions</h2><div class="chart-grid">{"".join(cards)}</div></section>'


# ─── Chart data builder ──────────────────────────────────────────────────────

def _build_chart_data(matchup_samples):
    """Build JSON-serializable chart data for all sample games."""
    charts = {}
    palette = ["#38bdf8", "#f87171", "#4ade80", "#fbbf24", "#a78bfa", "#fb923c"]
    for (s1, s2), games in sorted(matchup_samples.items()):
        for gi, game in enumerate(games[:3]):
            chart_id = f"chart_{_slug(s1)}_{_slug(s2)}_{gi}"
            if not game.round_history:
                continue
            labels = [str(rh[0]["round"]) for rh in game.round_history]
            datasets = []
            for pi in range(game.num_players):
                scores = [rh[pi]["score"] for rh in game.round_history]
                datasets.append({
                    "label": game.strategy_names[pi],
                    "data": scores,
                    "borderColor": palette[pi % len(palette)],
                    "backgroundColor": palette[pi % len(palette)] + "33",
                    "tension": 0.3,
                    "fill": False,
                    "pointRadius": 2,
                })
            charts[chart_id] = {"labels": labels, "datasets": datasets}
    return charts


def _chart_js():
    """JavaScript to render all charts."""
    return """
document.addEventListener('DOMContentLoaded', function() {
  Chart.defaults.color = '#94a3b8';
  Chart.defaults.borderColor = '#334155';
  for (const [id, data] of Object.entries(CHART_DATA)) {
    const el = document.getElementById(id);
    if (!el) continue;
    new Chart(el, {
      type: 'line',
      data: { labels: data.labels, datasets: data.datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: 'top', labels: { boxWidth: 12 } } },
        scales: {
          x: { title: { display: true, text: 'Round' } },
          y: { title: { display: true, text: 'VP (during game)' }, beginAtZero: true }
        }
      }
    });
  }
});"""


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _esc(s: str) -> str:
    return html.escape(str(s))

def _short(s: str) -> str:
    """Short name for tables."""
    return s.replace("Strategy", "").replace("Specialist", "Spec")[:14]

def _slug(s: str) -> str:
    return s.lower().replace(" ", "_")[:20]

def _pct_color(pct: float) -> str:
    """Color from red (0%) through yellow (50%) to green (100%)."""
    if pct >= 70:
        return "#166534"  # dark green
    elif pct >= 55:
        return "#15803d"  # green
    elif pct >= 45:
        return "#854d0e"  # yellow/amber
    elif pct >= 30:
        return "#9a3412"  # orange
    else:
        return "#991b1b"  # red
