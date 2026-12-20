# -*- coding: utf-8 -*-
"""Plotly 图表层。

原 Tkinter 版用 matplotlib 画图并把图嵌进 canvas；换成 Web 之后改用 Plotly：
图在浏览器里渲染，不受服务器字体影响（Linux 容器没有微软雅黑，matplotlib 会出方块），
而且自带缩放、悬停数值，演示的时候更好讲。
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

PALETTE = ["#4f8cff", "#34d399", "#fbbf24", "#f87171",
           "#a78bfa", "#22d3ee", "#f472b6", "#a3e635"]
PANEL = "#121d33"
GRID = "#24334f"
TEXT = "#e6edf7"
MUTED = "#8b9bb4"


def _fig(height: int = 380) -> go.Figure:
    f = go.Figure()
    f.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, PingFang SC, Noto Sans SC, sans-serif",
                  color=TEXT, size=13),
        margin=dict(l=56, r=24, t=48, b=48),
        colorway=PALETTE,
        hoverlabel=dict(bgcolor=PANEL, bordercolor=GRID, font_color=TEXT),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    f.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID)
    f.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID)
    return f


def empty(message: str = "暂无数据") -> go.Figure:
    f = _fig(220)
    f.add_annotation(text=message, showarrow=False, font=dict(size=15, color=MUTED))
    f.update_xaxes(visible=False)
    f.update_yaxes(visible=False)
    return f


# ------------------------------------------------------------------ 折线 / 柱状
def line(df: pd.DataFrame, x: str, y: str, title: str = "", name: str = "") -> go.Figure:
    if df is None or df.empty:
        return empty()
    f = _fig()
    f.add_trace(go.Scatter(
        x=df[x].astype(str), y=df[y], mode="lines+markers", name=name or y,
        line=dict(color=PALETTE[0], width=2.5), marker=dict(size=8),
        fill="tozeroy", fillcolor="rgba(79,140,255,0.12)"))
    f.update_layout(title=title, xaxis_title=x, yaxis_title=y, showlegend=False)
    return f


def bar(df: pd.DataFrame, x: str, y: str, title: str = "",
        horizontal: bool = False, text: bool = True) -> go.Figure:
    if df is None or df.empty:
        return empty()
    f = _fig()
    if horizontal:
        f.add_trace(go.Bar(
            x=df[y], y=df[x].astype(str), orientation="h",
            marker_color=PALETTE[0], text=df[y].round(1) if text else None,
            textposition="outside"))
        f.update_layout(title=title, xaxis_title=y, yaxis_title=x)
    else:
        f.add_trace(go.Bar(
            x=df[x].astype(str), y=df[y],
            marker_color=[PALETTE[i % len(PALETTE)] for i in range(len(df))],
            text=df[y].round(1) if text else None, textposition="outside"))
        f.update_layout(title=title, xaxis_title=x, yaxis_title=y)
    return f


def donut(labels, values, title: str = "", hole: float = 0.55) -> go.Figure:
    if labels is None or len(list(labels)) == 0:
        return empty()
    f = _fig()
    f.add_trace(go.Pie(labels=list(labels), values=list(values), hole=hole,
                       textinfo="label+percent", marker=dict(line=dict(color=PANEL, width=2))))
    f.update_layout(title=title)
    return f


def hist(series: pd.Series, title: str = "", bins: int = 40) -> go.Figure:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return empty()
    f = _fig()
    f.add_trace(go.Histogram(x=s, nbinsx=bins, marker_color=PALETTE[0]))
    f.update_layout(title=title, xaxis_title="金额", yaxis_title="订单数", bargap=0.04)
    return f


def box(df: pd.DataFrame, x: str, y: str, title: str = "") -> go.Figure:
    if df is None or df.empty:
        return empty()
    f = _fig()
    f.add_trace(go.Box(x=df[x].astype(str), y=df[y], boxpoints="outliers",
                       marker_color=PALETTE[1]))
    f.update_layout(title=title, xaxis_title=x, yaxis_title=y, showlegend=False)
    return f


def scatter(df: pd.DataFrame, x: str, y: str, title: str = "",
            color: str | None = None, size: str | None = None,
            xlabel: str = "", ylabel: str = "") -> go.Figure:
    if df is None or df.empty:
        return empty()
    f = _fig()
    f.add_trace(go.Scatter(
        x=df[x], y=df[y], mode="markers",
        marker=dict(size=7, color=PALETTE[2], opacity=0.65,
                    line=dict(width=0.5, color=PANEL))))
    f.update_layout(title=title, xaxis_title=xlabel or x, yaxis_title=ylabel or y)
    return f


def heatmap(df: pd.DataFrame, title: str = "") -> go.Figure:
    """df 第一列是行索引（品类），其余列是月份。"""
    if df is None or df.empty:
        return empty()
    d = df.copy()
    d = d.set_index(d.columns[0])
    z = d.values
    f = _fig(460)
    f.add_trace(go.Heatmap(
        z=z, x=[str(c) for c in d.columns], y=[str(i) for i in d.index],
        colorscale=[[0, "#0e1729"], [0.5, "#1d4ed8"], [1, "#22d3ee"]],
        text=[[f"{v:,.0f}" for v in row] for row in z],
        texttemplate="%{text}", textfont=dict(size=11),
        colorbar=dict(title="GMV")))
    f.update_layout(title=title)
    return f


def bar_pairs(pairs, title: str = "", xlabel: str = "次数") -> go.Figure:
    """[(词, 次数), ...] → 横向条形。"""
    if not pairs:
        return empty()
    labels = [p[0] for p in pairs]
    values = [p[1] for p in pairs]
    f = _fig(420)
    f.add_trace(go.Bar(x=values, y=labels, orientation="h", marker_color=PALETTE[5],
                       text=values, textposition="outside"))
    f.update_layout(title=title, xaxis_title=xlabel, yaxis_title="",
                    yaxis=dict(autorange="reversed"))
    return f


def bar_simple(labels, values, title: str = "", ylabel: str = "",
               color: str | None = None) -> go.Figure:
    if labels is None or len(list(labels)) == 0:
        return empty()
    f = _fig()
    f.add_trace(go.Bar(x=list(labels), y=list(values),
                       marker_color=color or PALETTE[0],
                       text=[round(float(v), 1) for v in values], textposition="outside"))
    f.update_layout(title=title, yaxis_title=ylabel)
    return f


def gauge(score: float, label: str = "") -> go.Figure:
    f = _fig(260)
    f.add_trace(go.Indicator(
        mode="gauge+number",
        value=score,
        number=dict(font=dict(size=34, color=TEXT), valueformat=".3f"),
        title=dict(text=label, font=dict(size=14, color=MUTED)),
        gauge=dict(
            axis=dict(range=[0, 1], tickcolor=MUTED, tickfont=dict(color=MUTED)),
            bar=dict(color=PALETTE[0], thickness=0.28),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, 0.4], color="rgba(248,113,113,0.22)"),
                   dict(range=[0.4, 0.6], color="rgba(251,191,36,0.20)"),
                   dict(range=[0.6, 1], color="rgba(52,211,153,0.22)")],
            threshold=dict(line=dict(color="#e6edf7", width=2), thickness=0.8, value=score))))
    return f


def perf_bars(df: pd.DataFrame) -> go.Figure:
    """四种读法：耗时与内存并排。"""
    if df is None or df.empty:
        return empty()
    d = df.dropna(subset=["耗时(秒)"])
    f = go.Figure()
    f.add_trace(go.Bar(name="耗时(秒)", x=d["方案"], y=d["耗时(秒)"],
                       marker_color=PALETTE[0], yaxis="y",
                       text=d["耗时(秒)"].round(3), textposition="outside"))
    f.add_trace(go.Bar(name="内存(MB)", x=d["方案"], y=d["内存(MB)"],
                       marker_color=PALETTE[2], yaxis="y2",
                       text=d["内存(MB)"].round(2), textposition="outside"))
    f.update_layout(
        height=420, barmode="group",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, PingFang SC, sans-serif", color=TEXT, size=13),
        margin=dict(l=56, r=56, t=48, b=60), colorway=PALETTE,
        title="四种读法的耗时 / 内存对比",
        yaxis=dict(title="耗时(秒)", gridcolor=GRID, zerolinecolor=GRID),
        yaxis2=dict(title="内存(MB)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"))
    f.update_xaxes(gridcolor=GRID, tickangle=-12)
    return f
