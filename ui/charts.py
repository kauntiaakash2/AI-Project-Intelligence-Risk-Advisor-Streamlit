"""Plotly charts in the app's colours."""
from __future__ import annotations

from textwrap import wrap

import plotly.graph_objects as go
import streamlit as st

GREEN, BLUE, CORAL, LILAC, GREY = "#54e5ad", "#7088f0", "#ffab90", "#b9aeff", "#2a2f42"
LABELS = {"scope_clarity": "Scope clarity", "timeline_risk": "Timeline health", "blockers": "Blocker health"}
RADAR_ORDER = ("scope_clarity", "planned_dates", "timeline_risk", "due_work_closed", "finished_on_time",
               "blockers", "task_ownership", "evidence_quality")


def _show(figure: go.Figure, key: str, height: int, alt: str, side: int = 10) -> None:
    figure.update_layout(height=height, margin=dict(l=side, r=side, t=max(10, side * .8), b=max(10, side * .8)), showlegend=False,
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(family="DM Sans, sans-serif", color="#e0e1e6", size=13),
                         hoverlabel=dict(bgcolor="#10131f", bordercolor="#3a415c", align="left"))
    st.plotly_chart(figure, key=key, config={"displayModeBar": False}, alt=alt)


def donut(key: str, parts: list[tuple[str, float, str, str]], centre: str, name: str) -> None:
    """parts: (label, value, colour, hover text)"""
    labels, values, colours, hover = zip(*parts)
    figure = go.Figure(go.Pie(labels=labels, values=values, marker=dict(colors=colours), hole=.72, sort=False, direction="clockwise",
                              textinfo="none", customdata=hover, hovertemplate="<b>%{label}</b><br>%{customdata}<extra></extra>"))
    figure.add_annotation(text=f"<b>{centre}</b>", showarrow=False, font=dict(size=30, color="#fff"))
    _show(figure, key, 230, f"{name}: " + ", ".join(f"{label} {value:g}" for label, value in zip(labels, values)))
    st.html("".join(f'<span style="display:inline-block;margin:0 16px 4px 0;font-size:.84rem">'
                    f'<i style="display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;'
                    f'background:{colour}"></i>{label} · {value:g}</span>'
                    for label, value, colour in zip(labels, values, colours)))


def bars(key: str, rows: list[tuple[str, float, str]], name: str, colour: str = BLUE, top: float | None = None) -> None:
    """rows: (label, value, text shown beside the bar)"""
    labels, values, texts = zip(*rows)
    figure = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker=dict(color=colour, cornerradius=6), text=texts,
                              textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{text}<extra></extra>"))
    figure.update_xaxes(visible=False, range=[0, (top or max([*values, 1])) * 1.3], fixedrange=True)
    figure.update_yaxes(autorange="reversed", fixedrange=True, ticksuffix="  ", automargin=True)
    _show(figure, key, 44 * len(rows) + 30, f"{name}: " + ", ".join(f"{label} {text}" for label, _, text in rows))


def radar(key: str, health: dict, measures: list[dict]) -> None:
    axes = {item["key"]: (item["label"], item["score"], item["detail"]) for item in measures}
    for name, dimension in health["dimensions"].items():
        axes[name] = (LABELS[name], dimension["score"], "Counts towards the overall score")
    points = [axes[name] for name in RADAR_ORDER if name in axes and axes[name][1] is not None]
    if len(points) < 3:
        st.caption("Not enough scored areas to draw this chart yet.")
        return
    labels = [f"{'<br>'.join(wrap(label, 11))}<br><b>{score}</b>" for label, score, _ in points]
    closed = [*points, points[0]]
    figure = go.Figure([
        go.Scatterpolar(r=[health["target"]] * len(closed), theta=[*labels, labels[0]], mode="lines", hoverinfo="skip",
                        line=dict(color=BLUE, dash="dash", width=1.5), fill="toself", fillcolor="rgba(112,136,240,.12)"),
        go.Scatterpolar(r=[score for _, score, _ in closed], theta=[*labels, labels[0]], mode="lines+markers",
                        line=dict(color="#1fae86", width=2), fill="toself", fillcolor="rgba(31,174,134,.3)", marker=dict(size=8),
                        customdata=[[label, detail] for label, _, detail in closed],
                        hovertemplate="<b>%{customdata[0]}: %{r}/100</b><br>%{customdata[1]}<extra></extra>")])
    figure.update_polars(bgcolor="rgba(0,0,0,0)", angularaxis=dict(gridcolor="#ffffff1f", linecolor="#ffffff1f", rotation=90),
                         radialaxis=dict(range=[0, 100], showticklabels=False, gridcolor="#ffffff1f", linecolor="rgba(0,0,0,0)"))
    figure.update_layout(dragmode=False)
    _show(figure, key, 440, "Project health: " + ", ".join(f"{label} {score}" for label, score, _ in points), 80)
    st.caption(f"Green is this project. The dashed line is the planning target of {health['target']}.")


def score_steps(key: str, dimension: dict) -> list[str]:
    """How a dimension's score was worked out, in words."""
    def plural(count: int, word: str) -> str:
        return f"{count} {word}{'' if count == 1 else 's'}"

    if key == "scope_clarity":
        found = dimension["verified_fields"]
        return [f"{len(found)} of 4 sections verified × 25 = {dimension['score']}", f"Found: {', '.join(found)}"]
    tasks, notes = dimension["tasks"], dimension["notes"]
    kinds = ((("high", "high risk", 15), ("medium", "moderate risk", 8), ("low", "low risk", 3))
             if key == "timeline_risk" else (("blocker", "blocker", 15), ("decision", "pending decision", 5)))
    found = [f"{plural(notes['counted'][kind], word)} (−{rate}% each)" for kind, word, rate in kinds if notes["counted"][kind]]
    steps = []
    if tasks:
        state = "not overdue" if key == "timeline_risk" else "not blocked"
        steps.append(f"Task list: {tasks['clear']} of {tasks['open']} open tasks {state} = {tasks['points']} of {tasks['max']}"
                     if tasks["open"] else f"Task list: no open tasks = {tasks['points']} of {tasks['max']}")
    steps.append(f"Notes: {', '.join(found) or 'nothing extra found'} = {notes['points']} of {notes['max']}")
    if notes["already_counted"]:
        steps.append(f"{plural(notes['already_counted'], 'finding')} already counted in the task list")
    return steps
