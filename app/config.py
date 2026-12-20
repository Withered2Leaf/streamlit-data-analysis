# -*- coding: utf-8 -*-
"""项目统一配置：路径、深色主题配色、字体、依赖探测。"""
from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------- 路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
RES_DIR = os.path.join(BASE_DIR, "resources")

for _d in (DATA_DIR, REPORT_DIR, RES_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------- 深色主题
COLORS = {
    "bg": "#0b1220",           # 窗口底色
    "panel": "#121d33",        # 卡片/面板
    "panel_soft": "#16223c",   # 次级面板
    "sidebar": "#070d1a",      # 左侧导航
    "sidebar_hover": "#132038",
    "sidebar_active": "#1d4ed8",
    "accent": "#4f8cff",
    "accent_soft": "#1b2d52",
    "accent2": "#22d3ee",
    "text": "#e6edf7",
    "muted": "#8b9bb4",
    "border": "#24334f",
    "grid": "#22314c",
    "good": "#34d399",
    "warn": "#fbbf24",
    "bad": "#f87171",
    "input": "#0e1729",
    "select": "#1e3a6b",
}

FONT_FAMILY = "Microsoft YaHei UI"
FONT_FALLBACK = "Microsoft YaHei"
MONO_FAMILY = "Consolas"

# ---------------------------------------------------------------- 图表
CHART_PALETTE = ["#4f8cff", "#34d399", "#fbbf24", "#f87171", "#a78bfa",
                 "#22d3ee", "#f472b6", "#a3e635"]

CHART_STYLE = {
    "figure.facecolor": COLORS["panel"],
    "axes.facecolor": COLORS["panel"],
    "savefig.facecolor": COLORS["panel"],
    "axes.edgecolor": COLORS["border"],
    "axes.labelcolor": COLORS["text"],
    "axes.titlecolor": COLORS["text"],
    "xtick.color": COLORS["muted"],
    "ytick.color": COLORS["muted"],
    "text.color": COLORS["text"],
    "grid.color": COLORS["grid"],
    "legend.facecolor": COLORS["panel_soft"],
    "legend.edgecolor": COLORS["border"],
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
}

# ---------------------------------------------------------------- 依赖
def _probe(name):
    try:
        __import__(name)
        return True
    except Exception:
        return False


HAS_JIEBA = _probe("jieba")
HAS_SNOWNLP = _probe("snownlp")
HAS_WORDCLOUD = _probe("wordcloud")
HAS_MATPLOTLIB = _probe("matplotlib")
HAS_PANDAS = _probe("pandas")


def python_info() -> str:
    return "Python %d.%d.%d" % sys.version_info[:3]


def dependency_report(short: bool = False):
    """返回 [(名称, 是否可用, 说明)]，供首页与“项目说明”页展示。

    short=True 时用短说明，方便塞进首页窄卡片；完整说明留给关于页。
    """
    rows = [
        ("pandas", HAS_PANDAS, "表格读写 / 清洗 / 聚合", "表格读取 / 清洗 / 聚合（必需）"),
        ("matplotlib", HAS_MATPLOTLIB, "图表绘制", "图表绘制（必需）"),
        ("jieba", HAS_JIEBA, "中文分词", "中文分词（缺失时自动降级为内置分词）"),
        ("snownlp", HAS_SNOWNLP, "情感分析", "情感分析（缺失时自动降级为词典法）"),
        ("wordcloud", HAS_WORDCLOUD, "词云图", "词云图（缺失时用词频条形图替代）"),
    ]
    return [(name, ok, s if short else long_) for name, ok, s, long_ in rows]


# ---------------------------------------------------------------- 常用文件
def data_path(name: str) -> str:
    return os.path.join(DATA_DIR, name)


FILES = {
    "orders": "orders.csv",
    "orders_gbk": "orders_gbk.csv",
    "users": "users.csv",
    "products": "products.csv",
    "big": "orders_big.csv",
    "news": "news_article.txt",
    "titles": "news_titles.csv",
    "comments": "comments.csv",
    "stopwords": "stopwords.txt",
    "userdict": "userdict.txt",
    "result": "my_file.txt",
}
