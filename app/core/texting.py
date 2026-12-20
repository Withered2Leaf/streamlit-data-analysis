# -*- coding: utf-8 -*-
"""中文文本分析核心：文件读写、清洗、分词、词频、TF-IDF、共现、主题。

jieba / sklearn / gensim 都是“可选加速器”：装了就用专业实现，
没装就用内置的简化算法顶上，保证界面在任何机房电脑上都能跑。
"""
from __future__ import annotations

import math
import os
import random
import re
from collections import Counter, defaultdict

from ..config import FILES, HAS_JIEBA, data_path

try:
    import jieba
    import jieba.posseg as pseg
except Exception:  # pragma: no cover
    jieba = None
    pseg = None


# 演示用预置文本：点按钮直接填进输入框
SAMPLES = [
    ("新闻稿", "人工智能正在改变我们的工作方式。过去需要分析师手工打开表格、一行行复制粘贴，"
              "现在只要写几行代码就能自动读取、清洗和统计。Python 的数据分析工具链已经比较成熟，"
              "pandas 负责表格处理，matplotlib 负责画图，jieba 负责中文分词，自然语言处理让文本分析"
              "进入新的阶段。大语言模型出现以后，很多原来需要专业团队才能完成的任务，现在一个人也做得动了。"
              "不过工具再好，前提还是数据要干净，指标要清楚，不然算出来的结果没法用。"),
    ("商品评论", "这个手机价格偏贵，性价比一般。收到货发现屏幕有一道很浅的划痕，联系客服想换一台，"
                "客服一直让我拍照上传，来回折腾了三天才同意。物流也慢，下单到收货等了半个月。"
                "不过拍照效果确实不错，夜景很干净，电池也够用一天，系统流畅没有卡顿。"
                "如果能便宜三百块，我会推荐给朋友，现在这个价格我再考虑考虑。"),
    ("课堂笔记", "文本分析的第一步是读取文件，第二步是清洗标点，第三步是分词，第四步是去掉停用词，"
                "第五步是统计词频，第六步是把结果画成图。每一步都要把中间结果打印出来，"
                "不然出了问题根本不知道是哪一步错了。分词这一步最容易出问题，"
                "专业名词经常被切成两半，需要自己维护一个自定义词典。停用词表也要按领域调整，"
                "通用停用词表放到专业语料上往往不够用。"),
    ("产品说明", "本产品采用铝合金外壳，重量约一点二公斤，支持蓝牙五点零连接，"
                "内置五千毫安时电池，连续工作时间可达十小时。接口方面提供一个全功能 USB-C 接口，"
                "两个 USB-A 接口和一个 HDMI 输出。使用前请先阅读说明书，"
                "首次使用建议充满电。产品保修两年，人为损坏不在保修范围内。"),
    ("客服对话", "用户：我上周买的耳机左边没有声音了，能换吗？客服：您好，请问订单号是多少？"
                "用户：订单号是 A20261103。客服：查到了，在保修期内，可以换新。"
                "麻烦您把耳机寄回，运费我们承担。用户：大概要多久？客服：收到后三个工作日寄出。"
                "用户：好的，谢谢。客服：不客气，有问题随时联系。"),
    ("旅游日记", "这次去杭州玩了三天，第一天去了西湖，沿着苏堤走了一圈，柳树很密，风一吹很凉快。"
                "第二天去了灵隐寺，人特别多，排队排了四十分钟。第三天在河坊街吃小吃，"
                "葱包桧和定胜糕都不错，价格也不贵。住宿选在西湖边上的民宿，晚上很安静，"
                "就是隔音差一点，隔壁说话能听见。整体来说值得再来一次。"),
    ("会议纪要", "本周例会主要内容：一、上周订单量环比增长百分之十二，主要来自华东地区；"
                "二、退货率上升到百分之三点五，需要排查原因；三、新版报表下周上线，"
                "开发同学负责联调；四、下个月开始做用户分层，运营同学先出方案。"
                "下次会议定在下周三上午十点，地点不变。"),
    ("科技短文", "深度学习的核心是多层神经网络，通过反向传播不断调整参数。"
                "训练一个模型通常需要三个条件：足够的数据、合适的网络结构、足够的算力。"
                "数据质量往往比模型结构更重要，因为再好的模型也学不到数据里没有的东西。"
                "评估模型不能只看准确率，还要看召回率和业务指标。"),
    ("美食点评", "这家店的招牌是红烧肉，肥而不腻，入口即化，配米饭很下饭。"
                "小菜里的拍黄瓜也做得不错，蒜味足。人均消费六十左右，在附近算便宜的了。"
                "缺点是店面小，中午要排队，服务员态度一般。周末去的话建议提前预定。"),
    ("校园通知", "各位同学：本周五下午两点在图书馆三楼报告厅举办数据分析讲座，"
                "内容包括 pandas 基础和可视化入门，请感兴趣的同学提前十分钟入场，"
                "现场座位有限，坐满为止。讲座结束后有一小时的上机练习，"
                "请自带笔记本电脑，并提前安装好 Python 环境。"),
    ("招聘要求", "岗位职责：负责业务数据的采集、清洗和分析，输出日报周报，"
                "配合产品做数据验证。任职要求：熟悉 SQL 和 Python，会使用 pandas 处理数据，"
                "了解常用的统计方法，有良好的沟通能力。加分项：有可视化经验，"
                "熟悉 matplotlib 或 Tableau，做过完整的分析项目。"),
    ("电影短评", "这部电影节奏很慢，前四十分钟几乎没有什么情节，差点睡着。"
                "后面剧情突然紧张起来，反转设计得挺巧妙，结尾那段长镜头很有味道。"
                "演员表演在线，配乐也好听，就是台词有点文艺，不太像正常人说话。"
                "总体来说值得一看，但不适合想放松的时候看。"),
]

# “随机一句”用的短句池：长短不一、语气不同，演示时每次点都不一样
RANDOM_POOL = [
    "这次活动办得挺好，人不少，组织也还算顺畅。",
    "东西收到了，包装很好，用了两天没发现问题，好评。",
    "不太满意，客服回复太慢，等了一整天才有人理我。",
    "今天的会开得有点久，不过该定的都定下来了。",
    "食堂的菜最近涨价了，分量倒是没变，有点不划算。",
    "地铁上人特别多，好在今天没迟到。",
    "这个功能用起来很顺手，比之前那版本强多了。",
    "打印出来的颜色偏暗，和屏幕上看到的完全不一样。",
    "老师讲得很细，就是节奏稍微快了点儿，后半段有点跟不上。",
    "周末去爬山，天气不错，山顶风大，风景是真的好。",
    "代码能跑通，但速度太慢，二十万行数据跑了两分钟。",
    "新买的键盘手感很好，打字声音也不大，值这个价。",
    "快递送错地址了，联系客服改了三天才找到。",
    "这本书前面几章还行，后面有点啰嗦，跳着看完的。",
    "面试一共三轮，问的问题不算难，就是流程太长了。",
    "空调外机声音有点大，晚上睡觉能听见，准备找师傅看看。",
    "数据清洗完发现少了七十多行，核对之后是重复订单被删掉了。",
    "小组作业分工还算清楚，就是最后合并的时候格式对不上。",
    "这部电影前半段有点闷，后半段反转挺意外的。",
    "口感一般，甜度可以自己选，性价比还行。",
    "电池续航比宣传的短，重度使用撑不到一天。",
    "图书馆位置挺多，就是插座太少，电脑没电只能换座位。",
    "客户临时改需求，加班到十点才把方案改完。",
    "停车位不好找，绕了三圈才停进去，其他都还行。",
]

CLEAN_RE = re.compile(r"[^\u4e00-\u9fa5a-zA-Z0-9]")
SENT_SPLIT_RE = re.compile(r"[。！？!?；;]+")


# =================================================================== 文件
def file_ops_demo() -> dict:
    """课件练习：写 3 行中文 → read() 一次读完 → for line 再读一次。"""
    path = data_path("my_file.txt")
    lines = ["第一行：Python 文件读写", "第二行：中文要用 utf-8", "第三行：with 会自动关闭文件"]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    with open(path, "r", encoding="utf-8") as f:
        whole = f.read()

    line_by_line = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line_by_line.append("%d: %s" % (i, line.rstrip("\n")))

    with open(path, "a", encoding="utf-8") as f:
        f.write("第四行：a 模式追加，不会覆盖原内容\n")

    with open(path, "r", encoding="utf-8") as f:
        after_append = len(f.readlines())

    return {
        "path": path,
        "write": "\n".join(lines),
        "read_all": whole,
        "read_lines": "\n".join(line_by_line),
        "append_lines": after_append,
        "modes": [
            ("r", "只读，文件必须存在；读中文务必 encoding='utf-8'"),
            ("w", "覆盖写，文件不存在则新建，存在则清空"),
            ("a", "追加写，指针在末尾，适合日志"),
            ("rb / wb", "二进制模式，图片、压缩包用，不能直接写 str"),
        ],
        "notes": [
            "read() 一次读完，返回一个大字符串；文件大时占内存。",
            "readlines() 返回列表，每行带 \\n；for line in f 逐行流式读，最省内存。",
            "write() 不会自动加换行，多行要自己拼 \\n；writelines() 同样不补 \\n。",
            "中文乱码九成是编码不对：Windows 记事本默认 GBK，Python 默认 UTF-8，必须显式声明。",
        ],
    }


def random_sentence():
    """随机一句：长示例和短句池里各挑一半的机会。"""
    if SAMPLES and random.random() < 0.45:
        return random.choice(SAMPLES)[1]
    return random.choice(RANDOM_POOL)


def read_text(path: str | None = None) -> str:
    with open(path or data_path(FILES["news"]), "r", encoding="utf-8") as f:
        return f.read()


def load_stopwords() -> set[str]:
    p = data_path(FILES["stopwords"])
    if not os.path.exists(p):
        return set()
    with open(p, "r", encoding="utf-8") as f:
        return {w.strip() for w in f if w.strip()}


# =================================================================== 清洗 / 分词
def clean_text(text: str) -> str:
    """只保留汉字、字母、数字，去掉标点与空白。"""
    return CLEAN_RE.sub("", text)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if len(s.strip()) > 1]


def _fallback_tokenize(text: str) -> list[str]:
    """没有 jieba 时的兜底：按 2-3 字滑窗切，保证词频/共现有东西可看。"""
    s = clean_text(text)
    toks = []
    i = 0
    while i < len(s):
        n = 3 if (i + 3 <= len(s) and i % 4 == 0) else 2
        toks.append(s[i:i + n])
        i += n
    return toks


def ensure_userdict():
    if jieba is None:
        return False
    p = data_path(FILES["userdict"])
    if os.path.exists(p):
        jieba.load_userdict(p)
        return True
    return False


def add_word(word: str, freq: int = 2000):
    """动态加词：让“大语言模型”不被切成“大/语言/模型”。"""
    if jieba is not None and word:
        jieba.add_word(word, freq=freq)
        return True
    return False


def tokenize(text: str, stopwords: set[str] | None = None,
             min_len: int = 2, use_userdict: bool = True) -> list[str]:
    """清洗 → 分词 → 去停用词 → 去单字。"""
    if stopwords is None:
        stopwords = load_stopwords()
    s = clean_text(text)
    if HAS_JIEBA and jieba is not None:
        if use_userdict:
            ensure_userdict()
        raw = jieba.lcut(s)
    else:
        raw = _fallback_tokenize(s)
    return [w for w in raw if len(w) >= min_len and w not in stopwords and not w.isdigit()]


def tokenize_detail(text: str, stopwords: set[str] | None = None) -> dict:
    """把每一步的中间结果都留下来，界面上逐步展示。"""
    if stopwords is None:
        stopwords = load_stopwords()
    raw_text = text
    cleaned = clean_text(text)
    if HAS_JIEBA and jieba is not None:
        ensure_userdict()
        seg = jieba.lcut(cleaned)
        engine = "jieba %s（精确模式 lcut）" % getattr(jieba, "__version__", "")
    else:
        seg = _fallback_tokenize(cleaned)
        engine = "内置滑窗分词（未安装 jieba）"
    no_stop = [w for w in seg if w not in stopwords]
    final = [w for w in no_stop if len(w) >= 2 and not w.isdigit()]
    return {
        "engine": engine,
        "chars": len(raw_text),
        "clean_chars": len(cleaned),
        "clean_ratio": len(cleaned) / max(len(raw_text), 1),
        "seg_count": len(seg),
        "seg_sample": " / ".join(seg[:60]),
        "stop_removed": len(seg) - len(no_stop),
        "short_removed": len(no_stop) - len(final),
        "final_count": len(final),
        "tokens": final,
        "stopword_count": len(stopwords),
    }


def pos_demo(text: str) -> list[tuple[str, str]]:
    """词性标注：只留名词（n 开头）作为关键词候选。"""
    if not HAS_JIEBA or pseg is None:
        return [(w, "未知") for w in tokenize(text)[:40]]
    ensure_userdict()
    out = []
    for w, flag in pseg.cut(clean_text(text)):
        if len(w) >= 2 and not w.isdigit():
            out.append((w, flag))
    return out


# =================================================================== 词频
def word_freq(tokens: list[str], topn: int = 10) -> list[tuple[str, int]]:
    return Counter(tokens).most_common(topn)


def freq_table(tokens: list[str], topn: int = 15) -> list[dict]:
    total = max(len(tokens), 1)
    return [{"词语": w, "次数": c, "占比": "%.2f%%" % (c / total * 100)}
            for w, c in Counter(tokens).most_common(topn)]


# =================================================================== TF-IDF
def tfidf(texts: list[str], topn: int = 8) -> dict:
    """手写 TF-IDF：tf = 词频/文档长度，idf = ln((1+N)/(1+df)) + 1。"""
    docs = [tokenize(t) for t in texts]
    df_counter = Counter()
    for d in docs:
        df_counter.update(set(d))
    n = len(docs)
    rows = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        total = max(len(d), 1)
        scored = []
        for w, c in tf.items():
            idf = math.log((1 + n) / (1 + df_counter[w])) + 1
            scored.append((w, (c / total) * idf))
        scored.sort(key=lambda x: -x[1])
        rows.append({"文档": i + 1, "关键词": "、".join("%s(%.3f)" % (w, s) for w, s in scored[:topn])})
    return {"rows": rows, "vocab": len(df_counter), "docs": n}


# =================================================================== 共现
def cooccurrence(tokens: list[str], window: int = 5, topn: int = 15) -> list[tuple[str, str, int]]:
    """窗口内共现，权重 = 共现次数。"""
    pair = defaultdict(int)
    for i, w in enumerate(tokens):
        for j in range(i + 1, min(i + 1 + window, len(tokens))):
            a, b = w, tokens[j]
            if a == b:
                continue
            key = tuple(sorted((a, b)))
            pair[key] += 1
    return [(a, b, c) for (a, b), c in sorted(pair.items(), key=lambda x: -x[1])[:topn]]


# =================================================================== 主题
def topic_demo(texts: list[str], k: int = 5) -> dict:
    """优先 gensim LDA；没装则用“共现聚类”给出可解释的替代结果。"""
    try:
        from gensim import corpora, models  # type: ignore
        docs = [tokenize(t) for t in texts]
        dic = corpora.Dictionary(docs)
        corpus = [dic.doc2bow(d) for d in docs]
        lda = models.LdaModel(corpus, num_topics=k, id2word=dic, passes=10, random_state=42)
        topics = []
        for i in range(k):
            words = lda.show_topic(i, topn=8)
            topics.append({"主题": "主题 %d" % (i + 1),
                           "关键词": "、".join(w for w, _ in words),
                           "权重": "、".join("%.3f" % p for _, p in words)})
        return {"engine": "gensim LdaModel（num_topics=%d）" % k, "topics": topics}
    except Exception:
        pass

    # 替代方案：按共现强度把高频词聚成 k 组（贪心），结果同样可解释
    tokens = tokenize(" ".join(texts))
    freq = Counter(tokens)
    top = [w for w, _ in freq.most_common(40)]
    pairs = {(a, b): c for a, b, c in cooccurrence(tokens, window=6, topn=400)}
    groups: list[list[str]] = []
    for w in top:
        placed = False
        for g in groups:
            if any(pairs.get(tuple(sorted((w, x))), 0) > 0 for x in g):
                g.append(w)
                placed = True
                break
        if not placed:
            groups.append([w])
        if len(groups) >= k:
            break
    topics = []
    for i, g in enumerate(groups[:k], 1):
        topics.append({"主题": "主题 %d" % i,
                       "关键词": "、".join(g[:8]),
                       "权重": "共现聚类（gensim 未安装）"})
    while len(topics) < k:
        topics.append({"主题": "主题 %d" % (len(topics) + 1), "关键词": "—", "权重": "—"})
    return {"engine": "内置共现聚类（未安装 gensim，LDA 结果会随语料规模提升）",
            "topics": topics}


def text_stats(text: str) -> dict:
    return {
        "字符数": len(text),
        "汉字数": len(re.findall(r"[\u4e00-\u9fa5]", text)),
        "行数": text.count("\n") + 1,
        "句子数": len(split_sentences(text)),
        "段落数": len([p for p in text.split("\n\n") if p.strip()]),
    }
