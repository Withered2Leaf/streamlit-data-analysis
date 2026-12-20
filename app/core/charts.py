# -*- coding: utf-8 -*-
"""图表工厂：每个函数返回一个 matplotlib Figure，由界面嵌入显示。

不调用 pyplot，避免和 Tkinter 的事件循环互相干扰。
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from ..config import CHART_PALETTE, CHART_STYLE, COLORS

plt.rcParams.update(CHART_STYLE)


def _fig(w=6.4, h=4.0):
    fig = Figure(figsize=(w, h), dpi=100)
    fig.patch.set_facecolor(COLORS["panel"])
    return fig


def _style(ax, title="", xlabel="", ylabel="", grid_axis="y"):
    ax.set_facecolor(COLORS["panel"])
    ax.set_title(title, color=COLORS["text"], fontsize=12, pad=10, loc="left")
    ax.set_xlabel(xlabel, color=COLORS["muted"], fontsize=9)
    ax.set_ylabel(ylabel, color=COLORS["muted"], fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["border"])
    ax.tick_params(colors=COLORS["muted"], labelsize=8)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=COLORS["grid"], linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)


def empty(message="暂无数据"):
    fig = _fig()
    ax = fig.add_subplot(111)
    ax.set_facecolor(COLORS["panel"])
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center",
            color=COLORS["muted"], fontsize=12)
    return fig


# ------------------------------------------------------------------ 业务图
def _ensure_gmv(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """df 若已聚合（含 GMV 列）直接用；否则按 by 对 amount 求和。"""
    if "GMV" in df.columns:
        return df[[by, "GMV"]].dropna(subset=[by]).sort_values(by).reset_index(drop=True)
    d = df.copy()
    d["amount"] = pd.to_numeric(d["amount"], errors="coerce")
    return (d.dropna(subset=[by, "amount"]).groupby(by, observed=True)["amount"]
            .sum().reset_index(name="GMV").sort_values(by).reset_index(drop=True))


def monthly_gmv(df: pd.DataFrame):
    df = _ensure_gmv(df, "month")
    fig = _fig(7.2, 3.8)
    ax = fig.add_subplot(111)
    x = df["month"].astype(str)
    y = df["GMV"]
    ax.plot(x, y, color=COLORS["accent"], linewidth=2.2, marker="o",
            markersize=5, markerfacecolor=COLORS["panel"],
            markeredgecolor=COLORS["accent"], label="GMV")
    ax.fill_between(range(len(x)), y, color=COLORS["accent"], alpha=0.13)
    for i, v in enumerate(y):
        ax.annotate("%.0f" % v, (i, v), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=7.5, color=COLORS["muted"])
    ax.set_xticks(range(len(x)))
    ax.set_xticklabels(x, rotation=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%.0f万" % (v / 10000) if v >= 10000 else "%.0f" % v))
    _style(ax, "月度 GMV 趋势", "月份", "成交额（元）")
    fig.tight_layout()
    return fig


def category_bar(df: pd.DataFrame):
    df = _ensure_gmv(df, "category")
    fig = _fig(6.6, 3.8)
    ax = fig.add_subplot(111)
    d = df.sort_values("GMV")
    colors = [COLORS["accent"] if i == len(d) - 1 else COLORS["accent_soft"]
              for i in range(len(d))]
    ax.barh(d["category"].astype(str), d["GMV"], color=colors, height=0.6)
    for i, v in enumerate(d["GMV"]):
        ax.text(v, i, " %.0f" % v, va="center", fontsize=8, color=COLORS["muted"])
    _style(ax, "品类 GMV 排名", "成交额（元）", "", grid_axis="x")
    fig.tight_layout()
    return fig


def city_donut(df: pd.DataFrame, value="GMV", name="city"):
    df = _ensure_gmv(df, name)
    fig = _fig(5.2, 4.2)
    ax = fig.add_subplot(111)
    d = df.sort_values(value, ascending=False)
    wedges, _, autotexts = ax.pie(
        d[value], labels=None, autopct=lambda p: "%.1f%%" % p if p >= 4 else "",
        colors=CHART_PALETTE[:len(d)], startangle=90,
        wedgeprops=dict(width=0.42, edgecolor=COLORS["panel"], linewidth=2),
        pctdistance=0.78, textprops=dict(color="#0b1220", fontsize=8))
    ax.legend(wedges, ["%s %.0f" % (a, b) for a, b in zip(d[name].astype(str), d[value])],
              loc="center left", bbox_to_anchor=(0.94, 0.5), frameon=False,
              labelcolor=COLORS["muted"], fontsize=8)
    ax.set_title("城市销售构成", color=COLORS["text"], fontsize=12, loc="left")
    fig.tight_layout()
    return fig


def weekday_bar(df: pd.DataFrame):
    df = _ensure_gmv(df, "weekday")
    fig = _fig(6.4, 3.4)
    ax = fig.add_subplot(111)
    order = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    d = df.set_index("weekday").reindex(order).fillna(0)
    colors = [COLORS["accent2"] if i >= 5 else COLORS["accent"] for i in range(len(d))]
    ax.bar(d.index, d["GMV"], color=colors, width=0.62, label="GMV")
    _style(ax, "工作日 / 周末的成交差异", "", "成交额（元）")
    fig.tight_layout()
    return fig


def amount_hist(series: pd.Series, bins=40):
    fig = _fig(6.8, 3.6)
    ax = fig.add_subplot(111)
    s = pd.to_numeric(series, errors="coerce").dropna()
    ax.hist(s, bins=bins, color=COLORS["accent"], alpha=0.85,
            edgecolor=COLORS["panel"], linewidth=0.6)
    med = float(s.median())
    ax.axvline(med, color=COLORS["warn"], linestyle="--", linewidth=1.4,
               label="中位数 %.0f" % med)
    ax.legend(frameon=False, labelcolor=COLORS["muted"], fontsize=8)
    _style(ax, "订单金额分布", "金额（元）", "订单数")
    fig.tight_layout()
    return fig


def box_by_category(m: pd.DataFrame):
    fig = _fig(6.8, 3.8)
    ax = fig.add_subplot(111)
    m = m.copy()
    m["amount"] = pd.to_numeric(m["amount"], errors="coerce")
    cats = list(m.groupby("category", observed=True)["amount"].median()
                .sort_values().index.astype(str))
    data = [m.loc[m["category"].astype(str) == c, "amount"].dropna().values for c in cats]
    try:
        bp = ax.boxplot(data, tick_labels=cats, patch_artist=True, widths=0.5,
                        medianprops=dict(color=COLORS["warn"], linewidth=1.6),
                        flierprops=dict(marker="o", markersize=2.5,
                                        markerfacecolor=COLORS["bad"], markeredgecolor="none"))
    except TypeError:  # matplotlib < 3.9 用 labels
        bp = ax.boxplot(data, labels=cats, patch_artist=True, widths=0.5,
                        medianprops=dict(color=COLORS["warn"], linewidth=1.6),
                        flierprops=dict(marker="o", markersize=2.5,
                                        markerfacecolor=COLORS["bad"], markeredgecolor="none"))
    for patch, color in zip(bp["boxes"], CHART_PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor(COLORS["border"])
    _style(ax, "各品类金额分布（箱线图识别异常）", "", "金额（元）")
    fig.tight_layout()
    return fig


def scatter_relation(m: pd.DataFrame):
    fig = _fig(6.4, 4.0)
    ax = fig.add_subplot(111)
    d = m.dropna(subset=["price", "amount"])
    sc = ax.scatter(d["price"], d["amount"], s=12, alpha=0.45,
                    c=d["amount"] / d["price"].replace(0, np.nan),
                    cmap="viridis", edgecolors="none")
    ax.set_xscale("symlog")
    ax.set_yscale("symlog")
    _style(ax, "单价 × 订单金额（颜色=购买件数近似）", "商品单价（元）", "订单金额（元）",
           grid_axis="both")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.ax.tick_params(colors=COLORS["muted"], labelsize=7)
    cb.outline.set_edgecolor(COLORS["border"])
    fig.tight_layout()
    return fig


def heatmap(pt: pd.DataFrame):
    """品类 × 月份 的 GMV 热图（Seaborn 风格，纯 matplotlib 实现）。"""
    fig = _fig(7.4, 3.8)
    ax = fig.add_subplot(111)
    data = pt.set_index("category").drop(columns=["合计"], errors="ignore")
    data = data.drop(index=["合计"], errors="ignore")
    mat = data.to_numpy(dtype=float)
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels([str(c) for c in data.columns], rotation=0, fontsize=8)
    ax.set_yticks(range(data.shape[0]))
    ax.set_yticklabels([str(i) for i in data.index], fontsize=8)
    vmax = np.nanmax(mat) if mat.size else 1
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, "%.0f" % v, ha="center", va="center", fontsize=7,
                    color="white" if v > vmax * 0.55 else COLORS["text"])
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.ax.tick_params(colors=COLORS["muted"], labelsize=7)
    cb.outline.set_edgecolor(COLORS["border"])
    ax.set_title("品类 × 月份 GMV 热图", color=COLORS["text"], fontsize=12, loc="left")
    ax.set_facecolor(COLORS["panel"])
    for s in ax.spines.values():
        s.set_color(COLORS["border"])
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 文本图
def word_bar(pairs: list[tuple[str, int]], topn=10):
    fig = _fig(6.8, 4.6)
    ax = fig.add_subplot(111)
    d = list(reversed(pairs[:topn]))
    words = [w for w, _ in d]
    vals = [c for _, c in d]
    colors = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(d))]
    ax.barh(words, vals, color=colors, height=0.62, alpha=0.9)
    ax.tick_params(axis="y", labelsize=8)
    for i, v in enumerate(vals):
        ax.text(v, i, " %d" % v, va="center", fontsize=8, color=COLORS["muted"])
    _style(ax, "词频 Top %d" % len(d), "出现次数", "", grid_axis="x")
    fig.tight_layout()
    return fig


def sentiment_bar(dist: pd.DataFrame):
    fig = _fig(5.6, 3.4)
    ax = fig.add_subplot(111)
    color_map = {"正面": COLORS["good"], "中性": COLORS["warn"], "负面": COLORS["bad"]}
    colors = [color_map.get(str(k), COLORS["accent"]) for k in dist["情感"]]
    bars = ax.bar(dist["情感"].astype(str), dist["条数"], color=colors, width=0.5)
    for b, v in zip(bars, dist["条数"]):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom",
                fontsize=9, color=COLORS["muted"])
    _style(ax, "情感分布", "", "评论数")
    fig.tight_layout()
    return fig


def score_scatter(df: pd.DataFrame):
    """每条评论的情感分（点）与 0.4/0.6 两条阈值线。"""
    fig = _fig(7.2, 3.4)
    ax = fig.add_subplot(111)
    y = df["SnowNLP分"].to_numpy(dtype=float)
    x = np.arange(len(y))
    color_map = {"正面": COLORS["good"], "中性": COLORS["warn"], "负面": COLORS["bad"]}
    colors = [color_map.get(v, COLORS["accent"]) for v in df["机器"]]
    ax.scatter(x, y, c=colors, s=26, zorder=3)
    ax.axhline(0.4, color=COLORS["bad"], linestyle="--", linewidth=1)
    ax.axhline(0.6, color=COLORS["good"], linestyle="--", linewidth=1)
    ax.axhspan(0.4, 0.6, color=COLORS["warn"], alpha=0.07)
    ax.set_ylim(0, 1)
    ticks = x[::2] if len(x) > 8 else x
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(i + 1) for i in ticks], fontsize=8)
    _style(ax, "情感得分与阈值线", "评论编号", "情感分")
    fig.tight_layout()
    return fig


def cooccur_bar(pairs: list[tuple[str, str, int]], topn=10):
    fig = _fig(6.6, 3.8)
    ax = fig.add_subplot(111)
    d = list(reversed(pairs[:topn]))
    labels = ["%s—%s" % (a, b) for a, b, _ in d]
    vals = [c for _, _, c in d]
    ax.barh(labels, vals, color=COLORS["accent2"], height=0.6, alpha=0.85)
    _style(ax, "词对共现强度", "共现次数", "", grid_axis="x")
    fig.tight_layout()
    return fig

def gauge(score: float, label: str = ""):
    """单条文本的情感分：0~1 刻度条 + 0.4/0.6 阈值线。"""
    fig = _fig(6.4, 2.2)
    ax = fig.add_subplot(111)
    color = {"正面": COLORS["good"], "中性": COLORS["warn"],
             "负面": COLORS["bad"]}.get(label, COLORS["accent"])
    ax.barh([0], [score], height=0.42, color=color, alpha=0.9, zorder=3)
    ax.barh([0], [1.0], height=0.42, color=COLORS["panel_soft"], zorder=1)
    for v, c in ((0.4, COLORS["bad"]), (0.6, COLORS["good"])):
        ax.axvline(v, color=c, linestyle="--", linewidth=1, alpha=0.8)
    ax.text(score, 0.32, "%.3f" % score, ha="center", va="bottom",
            fontsize=13, color=COLORS["text"], fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.55, 0.6)
    ax.set_yticks([])
    ax.set_xticks([0, 0.4, 0.6, 1.0])
    ax.tick_params(axis="x", labelsize=8, colors=COLORS["muted"])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["border"])
    ax.set_title("%s  ·  0 负面 ← 0.4 / 0.6 → 1 正面" % (label or "情感分"),
                 color=COLORS["text"], fontsize=10, loc="left", pad=8)
    fig.tight_layout()
    return fig
