# -*- coding: utf-8 -*-
"""情感分析：SnowNLP 优先，缺失时用“情感词典 + 否定词”兜底。

课件里那条主线仍然完整保留：
L1 否定词处理 → L2 情感词典 → L3 有监督训练 → L4 特征融合 → L5 预训练模型。
界面里前两层是真跑，后三层给出可直接抄进作业的代码与说明。
"""
from __future__ import annotations

import os
import re

import pandas as pd

from ..config import FILES, HAS_SNOWNLP, data_path

try:
    from snownlp import SnowNLP  # type: ignore
except Exception:  # pragma: no cover
    SnowNLP = None


# ------------------------------------------------------------------ 词典
# 演示用预置评论：正面 / 负面 / 中性 / 反语
SAMPLES = [
    ("明显好评", "这部剧太好看了，剧情紧凑，演员演技在线，强烈推荐。"),
    ("明显差评", "质量很差，收到就是坏的，已经退货了，客服还爱答不理。"),
    ("中性描述", "一般般，没什么感觉，谈不上好也谈不上坏。"),
    ("反语难判", "真是太好了呢，等了半个月才到（白眼）。"),
    ("否定句", "不算差，但也不值得推荐，价格还偏贵。"),
    ("长好评", "用了两个月来评价，做工很扎实，按键手感舒服，续航也够用，"
              "客服回复很快，有问题当天就解决了，这个价位很难找到更好的。"),
    ("长差评", "买之前看评价说不错，结果收到货一看包装就是拆过的，机器上还有指纹，"
              "联系客服说是我自己弄的，态度特别差，申请退款拖了一个星期，以后再也不会买了。"),
    ("有褒有贬", "外观挺好看的，屏幕素质也可以，就是电池不太耐用，一天要充两次，"
                "系统偶尔会卡一下，整体还算满意吧。"),
    ("平淡陈述", "收到货了，包装完整，还没开始用，先给个好评。"),
    ("强烈推荐", "回购第三次了，家里人都说好用，价格实惠，物流也快，值得推荐给身边的朋友。"),
    ("失望吐槽", "说好的赠品没有发，问客服说过期了，宣传页上根本没写期限，感觉被套路了。"),
    ("中性偏负", "东西是正品，但发货太慢了，下单五天才发，急用的话不建议在这家买。"),
]

POS_WORDS = {
    "好": 1.0, "很好": 1.4, "不错": 1.2, "满意": 1.3, "喜欢": 1.3, "推荐": 1.2,
    "快": 0.8, "方便": 1.0, "便宜": 1.0, "划算": 1.1, "精致": 1.0, "漂亮": 1.1,
    "棒": 1.3, "优秀": 1.3, "惊喜": 1.4, "舒服": 1.0, "值得": 1.0, "耐用": 1.0,
    "清晰": 0.9, "流畅": 0.9, "热情": 1.0, "及时": 0.9, "完美": 1.5, "好评": 1.2,
    "实惠": 1.0, "良心": 1.1, "给力": 1.2, "超值": 1.3, "点赞": 1.2, "稳": 0.7,
    "好看": 1.1, "好吃": 1.1, "合适": 0.9, "干净": 0.9, "专业": 1.0, "耐心": 1.0,
}
NEG_WORDS = {
    "差": 1.2, "很差": 1.5, "失望": 1.4, "垃圾": 1.6, "退货": 1.0, "退款": 0.9,
    "坏": 1.3, "破损": 1.2, "划痕": 1.0, "慢": 0.9, "贵": 1.0, "坑": 1.3,
    "假": 1.5, "骗": 1.5, "难用": 1.2, "卡": 0.9, "掉线": 1.0, "异味": 1.1,
    "后悔": 1.3, "恶心": 1.4, "糟糕": 1.4, "一般": 0.4, "无感": 0.5, "敷衍": 1.2,
    "不耐用": 1.2, "色差": 0.8, "瑕疵": 1.1, "投诉": 1.2, "生气": 1.2, "无语": 1.1,
}
NEGATION = {"不", "没", "没有", "别", "勿", "未", "无", "非", "莫", "勿", "不太", "不怎么", "不是"}
DEGREE = {"很": 1.3, "太": 1.4, "非常": 1.5, "特别": 1.4, "超级": 1.5, "极": 1.6,
          "有点": 0.7, "稍微": 0.6, "略": 0.6, "比较": 0.9, "挺": 1.0, "真": 1.2}


def label_of(score: float) -> str:
    """课件阈值：<0.4 负面，0.4~0.6 中性，>0.6 正面。"""
    if score < 0.4:
        return "负面"
    if score <= 0.6:
        return "中性"
    return "正面"


def snow_score(text: str) -> float | None:
    if SnowNLP is None:
        return None
    try:
        return float(SnowNLP(text).sentiments)
    except Exception:
        return None


def lexicon_score(text: str) -> dict:
    """情感词典法：带否定词翻转与程度副词加权。"""
    s = re.sub(r"[^\u4e00-\u9fa5a-zA-Z]", " ", text)
    pos = neg = 0.0
    detail = []
    for w, weight in list(POS_WORDS.items()) + list(NEG_WORDS.items()):
        if w not in s:
            continue
        sign = 1.0 if w in POS_WORDS else -1.0
        idx = 0
        while True:
            idx = s.find(w, idx)
            if idx < 0:
                break
            prefix = s[max(0, idx - 4):idx]
            mult = 1.0
            negated = False
            for nw in NEGATION:
                if prefix.endswith(nw):
                    negated = True
                    break
            for dw, dm in DEGREE.items():
                if prefix.endswith(dw):
                    mult *= dm
            val = sign * weight * mult
            if negated:
                val = -val
            if val >= 0:
                pos += val
            else:
                neg += -val
            detail.append((w, round(val, 2), "否定" if negated else "直接"))
            idx += len(w)

    total = pos + neg
    score = 0.5 if total == 0 else pos / total
    # 压到 0~1 之间并让极端值更明显
    score = 0.5 + (score - 0.5) * min(1.0, total / 3.0)
    return {"score": round(score, 4), "pos": round(pos, 2), "neg": round(neg, 2),
            "hits": detail[:12], "total": round(total, 2)}


def analyze(text: str) -> dict:
    """单条文本：SnowNLP 分数 + 词典分数 + 最终标签。"""
    s = snow_score(text)
    lex = lexicon_score(text)
    final = s if s is not None else lex["score"]
    return {
        "text": text,
        "score": round(final, 4),
        "label": label_of(final),
        "engine": "SnowNLP" if s is not None else "情感词典（SnowNLP 未安装）",
        "lex_score": lex["score"],
        "pos": lex["pos"],
        "neg": lex["neg"],
        "hits": lex["hits"],
    }


def negation_demo() -> list[dict]:
    """L1：否定词让情感反转，且否定词不能进停用词表。"""
    cases = ["我喜欢这个设计", "我不喜欢这个设计", "这个设计不太好看",
             "不是不好用，是很不好用", "质量很好，但是物流太慢了"]
    out = []
    for t in cases:
        lex = lexicon_score(t)
        out.append({"文本": t, "词典分": lex["score"], "命中": "、".join(
            "%s(%+.1f,%s)" % (w, v, k) for w, v, k in lex["hits"]) or "—",
            "标签": label_of(lex["score"])})
    return out


def analyze_comments(path: str | None = None) -> tuple[pd.DataFrame, dict]:
    """逐条打分并与人工标注对比，统计一致率。"""
    p = path or data_path(FILES["comments"])
    df = pd.read_csv(p, encoding="utf-8-sig")
    rows = []
    for _, r in df.iterrows():
        res = analyze(str(r["comment"]))
        rows.append({
            "评论": r["comment"],
            "人工": r["human_label"],
            "SnowNLP分": res["score"],
            "机器": res["label"],
            "一致": "✔" if res["label"] == r["human_label"] else "✘",
        })
    out = pd.DataFrame(rows)
    agree = int((out["一致"] == "✔").sum())
    summary = {
        "total": len(out),
        "agree": agree,
        "accuracy": agree / max(len(out), 1),
        "engine": "SnowNLP" if HAS_Snownlp() else "情感词典（未安装 SnowNLP）",
        "errors": out[out["一致"] == "✘"].to_dict("records"),
    }
    return out, summary


def HAS_Snownlp() -> bool:
    return HAS_SNOWNLP and SnowNLP is not None


def distribution(df: pd.DataFrame) -> pd.DataFrame:
    return (df["机器"].value_counts().rename_axis("情感").reset_index(name="条数"))


def misjudge_analysis() -> list[str]:
    return [
        "语境依赖：“这个价格真便宜”在二手场景可能是夸，在奢侈品场景可能是贬。词典只认词，不认场景。",
        "否定嵌套：“不是不好用”是双重否定表肯定，规则法要叠加奇偶判断，容易漏。",
        "反语与语气：“真是太好了呢，等了半个月”字面全正面，实际强烈负面；表情/标点/上下文缺一不可。",
        "程度与转折：“质量好但物流慢”，一句话两种情感，整句打分只能给一个折中值，应做分句（aspect）分析。",
        "领域黑话：“这波血赚”“yyds”词典里没有，需要领域词表或预训练模型。",
        "样本偏差：14 条评论只能验证流程，不能证明模型好；上线前要有几百条以上、分布均衡的标注集。",
    ]


def advanced_roadmap() -> list[dict]:
    """L3~L5 的代码骨架，直接在作业报告里引用。"""
    return [
        {"层级": "L3 有监督训练", "依赖": "snownlp",
         "代码": "from snownlp import sentiment\nsentiment.train('neg.txt', 'pos.txt')\nsentiment.save('sentiment.marshal')",
         "说明": "准备正负两个纯文本语料（一行一条），训练后 SnowNLP 会用新模型打分。语料领域必须和目标一致。"},
        {"层级": "L4 特征融合", "依赖": "scikit-learn",
         "代码": ("from sklearn.feature_extraction.text import TfidfVectorizer\n"
                  "from sklearn.svm import SVC\n"
                  "from scipy.sparse import hstack\n"
                  "X = TfidfVectorizer(max_features=5000).fit_transform(texts)\n"
                  "s = np.array([[SnowNLP(t).sentiments] for t in texts])\n"
                  "clf = SVC(kernel='linear').fit(hstack([X, s]), y)"),
         "说明": "把词典/模型分数当成一个额外特征拼进 TF-IDF，通常比单用任一方都稳。"},
        {"层级": "L5 预训练模型", "依赖": "transformers + torch",
         "代码": ("from transformers import pipeline\n"
                  "clf = pipeline('sentiment-analysis',\n"
                  "               model='uer/roberta-base-finetuned-jd-binary-chinese')\n"
                  "clf('屏幕很清晰，但是电池不耐用')"),
         "说明": "中文情感常用 RoBERTa-wwm / ERNIE 微调版；显存不够就用 ONNX 或 API。"},
        {"层级": "L5+ 大模型 API", "依赖": "openai / dashscope",
         "代码": ("resp = client.chat.completions.create(\n"
                  "    model='deepseek-chat',\n"
                  "    messages=[{'role':'user','content':'判断情感，只答正面/负面/中性：'+t}])\n"
                  "label = resp.choices[0].message.content"),
         "说明": "零样本效果好、可解释，但要注意成本、延迟与数据合规；批量任务先抽样评估。"},
    ]

# “随机一句”补充的短句（褒贬中性都有，方便演示判定效果）
EXTRA = [
    "味道还行，就是上菜太慢了。",
    "物流很快，第二天就到了，包装也没磕碰。",
    "用了一个月，没什么毛病，比较省心。",
    "客服态度挺好，问题当天就解决了。",
    "东西和图片差得有点多，颜色偏深。",
    "价格贵了点，质量对得起这个价。",
    "还行吧，能用，不惊艳。",
    "第二次回购了，家里人都说好。",
    "打开就有一股味道，晾了两天才散。",
    "说好的赠品没发，问了两遍才补。",
    "挺安静的，晚上睡觉不受影响。",
    "尺寸比想象中小，退货又嫌麻烦。",
    "整体满意，就是说明书太简单了。",
    "这价格还要啥自行车，值了。",
    "等了半个月才发货，体验一般。",
    "孩子很喜欢，天天抱着玩。",
    "屏幕有点漏光，白天看不出来，晚上明显。",
    "售后很给力，免费换了新的。",
    "不推荐，用了三天就卡。",
    "平平无奇，没什么特别好说的。",
]
