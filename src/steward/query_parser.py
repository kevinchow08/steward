"""搜索查询结构化条件解析（Self-Query Parser：2B 槽位抽取 + Python 确定性日历/格式引擎）。

设计分工（来自真实调参集实测结论）：
- 端侧 2B 量化模型（关闭 thinking 时）擅长"读懂自然语言句法、切出哪个词是目录名/格式词/时间词"，
  但不擅长在单个 token 里心算日历加减法（例如同时算"去年=2025"+"四季度=10~12月"+"月末几天"），
  也不适合带 ["string", "null"] 联合类型的复杂 GBNF 语法。
- 因此采用最稳健的两段式协作：
  1. 本地 2B 模型只负责做纯字符串"原词切分"：输出扁平的 {time_text, format_text, folder_text, topic_query}
     （无算术转换，无 null 联合类型，全部用空字符串 "" 表示无）。比如"个人技术文档输出里
     React Native 相关的文档"，即使没有"文件夹"三个字，模型也能准确切出 folder_text="个人技术文档输出"。
  2. Python 确定性解析引擎负责把 time_text（结合 reference_date）精确换算为 (date_from, date_to, date_type)，
     把 format_text 核验映射为 doc_kinds，并校验所有槽位确实源自原句、绝不无中生有。
  3. 离线兜底：当本机未启动 llama-server 时，自动回退到纯 Python 规则抽取显式时间、显式格式
     和"XX文件夹/目录下"，不报错、不阻塞搜索，且依然保留常见条件过滤能力。
"""

import calendar
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import List, Optional, Tuple

import httpx
from openai import OpenAI

from steward.tagging import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL


@dataclass
class ParsedQuery:
    """一次搜索查询的条件拆解结果。"""

    raw_query: str
    topic_query: str
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    date_type: str = "auto"  # "auto"（优先业务日期） | "file"（明确指整理/修改/下载等文件时间）
    doc_kinds: List[str] = field(default_factory=list)
    location: Optional[str] = None
    # 当用户只给了硬过滤条件而没有额外内容主题词时（如"个人技术文档输出文件夹里的 HTML 网页"、
    # "下载目录里的 PDF 文件"），标记为纯条件列举查询，避免拿被剥空的泛化词（如"网页/文件"）送进精排误杀结果。
    is_pure_filter: bool = False
    parser_status: str = "ok"  # "ok" | "fallback_offline" | "fallback_error" | "disabled"
    parse_seconds: float = 0.0

    @property
    def has_filters(self) -> bool:
        return bool(self.date_from or self.date_to or self.doc_kinds or self.location)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["has_filters"] = self.has_filters
        return data

    def format_summary(self) -> str:
        """生成便于 CLI 和 search.log 展示的一行条件摘要。"""
        if not self.has_filters:
            return "无附加过滤条件"
        parts = []
        if self.date_from or self.date_to:
            mode = "文件时间" if self.date_type == "file" else "文档日期"
            parts.append(f"{mode}={self.date_from or '*'}~{self.date_to or '*'}")
        if self.doc_kinds:
            parts.append(f"格式={','.join(self.doc_kinds)}")
        if self.location:
            parts.append(f"位置={self.location}")
        parts.append(f"核心词={self.topic_query!r}")
        return " | ".join(parts)


# 全部使用纯 string 类型（空字符串 "" 代表无），避开 llama.cpp GBNF 在 ["string", "null"]
# 联合类型上容易把量化小模型带偏的坑（与 tagging.py 的 schema 风格一致）。
_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "time_text": {"type": "string"},
        "format_text": {"type": "string"},
        "folder_text": {"type": "string"},
        "topic_query": {"type": "string"},
    },
    "required": ["time_text", "format_text", "folder_text", "topic_query"],
}

_CN_NUMBERS = {
    "零": 0, "〇": 0, "一": 1, "元": 1, "正": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    "十一": 11, "十二": 12,
}

_EN_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_EN_MONTH_PAT = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

# 查询中如果包含明确的文件操作动词（中英文），时间条件指文件修改/整理时间而非单据内部日期。
_FILE_TIME_ACTION_PATTERN = re.compile(
    r"(?:整理|修改|编辑|创建|下载|保存|放进|准备|备份|导入|改动)"
    r"|(?i:\b(?:modified|edited|updated|created|downloaded|saved|organized|prepared|imported|backed\s*up)\b)"
)

# 格式识别规则（按精确度从高到低匹配，覆盖中英文表达）
_FORMAT_RULES = [
    ("excel", re.compile(r"(?i)(?<![a-z0-9])(?:excel|xlsx?)(?![a-z0-9])")),
    ("csv", re.compile(r"(?i)(?<![a-z0-9])[ct]sv(?![a-z0-9])")),
    ("spreadsheet", re.compile(r"(?:电子表格|数据表|表格文件|表格)|(?i:\bspreadsheets?\b)")),
    ("word", re.compile(r"(?i)(?<![a-z0-9])(?:word|docx?)(?![a-z0-9])")),
    ("pdf", re.compile(r"(?i)(?<![a-z0-9])pdf(?![a-z0-9])")),
    ("ppt", re.compile(r"(?i)(?:(?<![a-z0-9])pptx?(?![a-z0-9])|\b(?:slides?|presentations?)\b|幻灯片|演示文稿)")),
    ("markdown", re.compile(r"(?i)(?<![a-z0-9])(?:markdown|md)(?![a-z0-9])")),
    ("text", re.compile(r"(?i)(?:(?<![a-z0-9])txt(?![a-z0-9])|\b(?:plain\s*text|text\s+files?)\b|纯文本|文本文件)")),
    ("json", re.compile(r"(?i)(?<![a-z0-9])jsonl?(?![a-z0-9])")),
    ("html", re.compile(r"(?i)(?:(?<![a-z0-9])html?(?![a-z0-9])|\bweb\s*pages?\b|(?:那个|那份|打开)?网页(?:文件|版)?)")),
]

# 当格式词只是修饰后面的"话题名词"（如"用 AI 做 PPT 的工作流"、"手机网页怎么做适配"、
# "how to optimize JSON parsing"）时，用户找的是方案/教程，不是那种后缀的文件。
_TOPIC_HEAD_AFTER_FORMAT_PATTERN = re.compile(
    r"(?i)(?:ppt|网页|html|json|csv|excel|word|pdf|markdown)\s*(?:的)?\s*"
    r"(?:工作流|教程|方案|原理|怎么|如何|为什么|报错|优化|适配|实践|指南|对比|性能|问题|学习|配置"
    r"|\b(?:workflow|tutorial|guide|optimization|performance|parsing|parser|syntax|error|issue|setup|config\w*)\b)"
    r"|(?i:\bhow\s+to\b.*\b(?:ppt|html|json|csv|excel|word|pdf|markdown)\b)"
)

# 离线兜底时，能用确定性规则直接识别的中英文显式目录表达（如"报销相关文件夹里的..."、"in Downloads folder"）
_EXPLICIT_FOLDER_PATTERN = re.compile(
    r"(?:(?i:\bin\s+(?:the\s+)?)?([A-Za-z0-9_\u4e00-\u9fff.-]{2,30}?)\s*(?:文件夹|目录|(?i:\bfolder\b|\bdirectory\b))\s*(?:里|下|中|内)?(?:的)?)"
)


def _parse_int_or_cn(token: str) -> Optional[int]:
    token = token.strip()
    if token.isdigit():
        return int(token)
    if token in _CN_NUMBERS:
        return _CN_NUMBERS[token]
    if token.startswith("十") and len(token) == 2 and token[1] in _CN_NUMBERS:
        return 10 + _CN_NUMBERS[token[1]]
    if token.endswith("十") and len(token) == 2 and token[0] in _CN_NUMBERS:
        return _CN_NUMBERS[token[0]] * 10
    if len(token) == 3 and token[1] == "十" and token[0] in _CN_NUMBERS and token[2] in _CN_NUMBERS:
        return _CN_NUMBERS[token[0]] * 10 + _CN_NUMBERS[token[2]]
    return None


def _month_range(year: int, month: int) -> Tuple[str, str]:
    last_day = calendar.monthrange(year, month)[1]
    return f"{year:04d}-{month:02d}-01", f"{year:04d}-{month:02d}-{last_day:02d}"


def _quarter_range(year: int, quarter: int) -> Tuple[str, str]:
    start_month = (quarter - 1) * 3 + 1
    end_month = start_month + 2
    end_day = calendar.monthrange(year, end_month)[1]
    return f"{year:04d}-{start_month:02d}-01", f"{year:04d}-{end_month:02d}-{end_day:02d}"


def _safe_ymd(year: int, month: int, day: int) -> Optional[str]:
    if not (1970 <= year <= 2099 and 1 <= month <= 12):
        return None
    max_day = calendar.monthrange(year, month)[1]
    if not (1 <= day <= max_day):
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def resolve_time_expression(
    text: str, reference_date: date
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """从文本（整句查询或模型切出的 time_text）中确定性解析时间范围。

    返回 (date_from, date_to, matched_span_text)；没有识别出时间条件时返回 (None, None, None)。
    把日历换算放在纯 Python 里完成，保证平闰年、大小月、季度、季节和相对时间 100% 精确。
    """
    if not text:
        return None, None, None

    # 1. 精确到日：2024年12月6日 / 今年3月5号 / 2024-12-06
    m = re.search(
        r"((?:(?:19|20)\d{2}\s*年|今年|本年|去年|前年)\s*(\d{1,2}|[一二三四五六七八九十]{1,2})\s*月\s*(\d{1,2}|[一二三四五六七八九十]{1,3})\s*[日号])",
        text,
    )
    if m:
        raw_span = m.group(1)
        year = _resolve_year_prefix(raw_span, reference_date)
        month = _parse_int_or_cn(m.group(2))
        day = _parse_int_or_cn(m.group(3))
        if year and month and day:
            ymd = _safe_ymd(year, month, day)
            if ymd:
                return ymd, ymd, raw_span

    m_iso = re.search(r"(?<!\d)(((?:19|20)\d{2})[-/.](\d{1,2})[-/.](\d{1,2}))(?!\d)", text)
    if m_iso:
        ymd = _safe_ymd(int(m_iso.group(2)), int(m_iso.group(3)), int(m_iso.group(4)))
        if ymd:
            return ymd, ymd, m_iso.group(1)

    # 英文具体日：Oct 15, 2024 / 15 October 2024
    m_en_day = re.search(
        rf"(?i)\b(({_EN_MONTH_PAT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+((?:19|20)\d{{2}}))\b",
        text,
    )
    if m_en_day:
        mo = _EN_MONTHS[m_en_day.group(2).lower().rstrip(".")]
        ymd = _safe_ymd(int(m_en_day.group(4)), mo, int(m_en_day.group(3)))
        if ymd:
            return ymd, ymd, m_en_day.group(1)

    m_en_day2 = re.search(
        rf"(?i)\b((\d{{1,2}})(?:st|nd|rd|th)?\s+({_EN_MONTH_PAT})\.?,?\s+((?:19|20)\d{{2}}))\b",
        text,
    )
    if m_en_day2:
        mo = _EN_MONTHS[m_en_day2.group(3).lower().rstrip(".")]
        ymd = _safe_ymd(int(m_en_day2.group(4)), mo, int(m_en_day2.group(2)))
        if ymd:
            return ymd, ymd, m_en_day2.group(1)

    # 2. 年份 + 季度 / 半年 / 季节 / 月份区间 / 单月
    year_pat = r"(?:(?:19|20)\d{2}\s*年|\d{2}\s*年|今年|本年|去年|前年)"

    # 2a. 季度：2025年二季度 / 2024年第四季度 / 去年第四季度 / 25年Q3 / 2025 Q2
    m_q = re.search(
        rf"(({year_pat})\s*(?:第?\s*([一二三四1234])\s*季度?|[Qq]([1-4])))",
        text,
    )
    if m_q:
        year = _resolve_year_prefix(m_q.group(2), reference_date)
        q = _parse_int_or_cn(m_q.group(3)) if m_q.group(3) else int(m_q.group(4))
        if year and q in (1, 2, 3, 4):
            start, end = _quarter_range(year, q)
            return start, end, m_q.group(1)

    m_q_en = re.search(r"(?i)(?<!\d)(((?:19|20)\d{2})\s*[-/]?\s*Q([1-4]))(?![a-z0-9])", text)
    if m_q_en:
        start, end = _quarter_range(int(m_q_en.group(2)), int(m_q_en.group(3)))
        return start, end, m_q_en.group(1)

    # 2b. 上半年 / 下半年
    m_half = re.search(rf"(({year_pat})\s*(上半年|下半年))", text)
    if m_half:
        year = _resolve_year_prefix(m_half.group(2), reference_date)
        if year:
            if m_half.group(3) == "上半年":
                return f"{year:04d}-01-01", f"{year:04d}-06-30", m_half.group(1)
            return f"{year:04d}-07-01", f"{year:04d}-12-31", m_half.group(1)

    # 2c. 季节：去年夏天 / 2025年春季 / 今年冬天
    m_season = re.search(rf"(({year_pat})\s*(春|夏|秋|冬)(?:天|季)?)", text)
    if m_season:
        year = _resolve_year_prefix(m_season.group(2), reference_date)
        season = m_season.group(3)
        if year:
            if season == "春":
                return f"{year:04d}-03-01", f"{year:04d}-05-31", m_season.group(1)
            if season == "夏":
                return f"{year:04d}-06-01", f"{year:04d}-08-31", m_season.group(1)
            if season == "秋":
                return f"{year:04d}-09-01", f"{year:04d}-11-30", m_season.group(1)
            if season == "冬":
                next_feb_end = calendar.monthrange(year + 1, 2)[1]
                return f"{year:04d}-12-01", f"{year + 1:04d}-02-{next_feb_end:02d}", m_season.group(1)

    # 2d. 月份区间：2025年1到3月 / 去年3月到5月
    m_mrange = re.search(
        rf"(({year_pat})\s*(\d{{1,2}}|[一二三四五六七八九十]{{1,2}})\s*月?\s*(?:到|至|-|~|—)\s*(\d{{1,2}}|[一二三四五六七八九十]{{1,2}})\s*月(?:份)?)",
        text,
    )
    if m_mrange:
        year = _resolve_year_prefix(m_mrange.group(2), reference_date)
        m1 = _parse_int_or_cn(m_mrange.group(3))
        m2 = _parse_int_or_cn(m_mrange.group(4))
        if year and m1 and m2 and 1 <= m1 <= 12 and 1 <= m2 <= 12:
            if m1 > m2:
                m1, m2 = m2, m1
            start, _ = _month_range(year, m1)
            _, end = _month_range(year, m2)
            return start, end, m_mrange.group(1)

    # 2e. 单月：2025年1月 / 2024 年 8 月 / 去年10月份 / 2025-01
    m_ym = re.search(
        rf"(({year_pat})\s*(\d{{1,2}}|[一二三四五六七八九十正元]{{1,2}})\s*月(?:份)?)",
        text,
    )
    if m_ym:
        year = _resolve_year_prefix(m_ym.group(2), reference_date)
        month = _parse_int_or_cn(m_ym.group(3))
        if year and month and 1 <= month <= 12:
            start, end = _month_range(year, month)
            return start, end, m_ym.group(1)

    m_ym_iso = re.search(r"(?<!\d)(((?:19|20)\d{2})[-/](\d{1,2}))(?![-/\d])", text)
    if m_ym_iso:
        year, month = int(m_ym_iso.group(2)), int(m_ym_iso.group(3))
        if 1970 <= year <= 2099 and 1 <= month <= 12:
            start, end = _month_range(year, month)
            return start, end, m_ym_iso.group(1)

    # 英文单月：January 2025 / Oct 2024
    m_en_ym = re.search(rf"(?i)\b(({_EN_MONTH_PAT})\.?,?\s+((?:19|20)\d{{2}}))\b", text)
    if m_en_ym:
        mo = _EN_MONTHS[m_en_ym.group(2).lower().rstrip(".")]
        start, end = _month_range(int(m_en_ym.group(3)), mo)
        return start, end, m_en_ym.group(1)

    # 2f. 年初 / 年底
    m_edge = re.search(rf"(({year_pat})\s*(年初|年底|年末))", text)
    if m_edge:
        year = _resolve_year_prefix(m_edge.group(2), reference_date)
        if year:
            if m_edge.group(3) == "年初":
                feb_end = calendar.monthrange(year, 2)[1]
                return f"{year:04d}-01-01", f"{year:04d}-02-{feb_end:02d}", m_edge.group(1)
            return f"{year:04d}-11-01", f"{year:04d}-12-31", m_edge.group(1)

    # 3. 纯相对时间短语（以 reference_date 为锚点）
    if m := re.search(r"(上上个?月)", text):
        y, mo = _shift_months(reference_date.year, reference_date.month, -2)
        s, e = _month_range(y, mo)
        return s, e, m.group(1)

    if m := re.search(r"(上个?月|(?i:\blast\s+month\b))", text):
        y, mo = _shift_months(reference_date.year, reference_date.month, -1)
        s, e = _month_range(y, mo)
        return s, e, m.group(1)

    if m := re.search(r"(这个?月|本月|当月|(?i:\bthis\s+month\b))", text):
        s, e = _month_range(reference_date.year, reference_date.month)
        return s, e, m.group(1)

    if m := re.search(r"(上个?季度|(?i:\blast\s+quarter\b))", text):
        cur_q = (reference_date.month - 1) // 3 + 1
        y, q = (reference_date.year - 1, 4) if cur_q == 1 else (reference_date.year, cur_q - 1)
        s, e = _quarter_range(y, q)
        return s, e, m.group(1)

    if m := re.search(r"(这个?季度|本季度|(?i:\bthis\s+quarter\b))", text):
        cur_q = (reference_date.month - 1) // 3 + 1
        s, e = _quarter_range(reference_date.year, cur_q)
        return s, e, m.group(1)

    if m := re.search(r"(上周|上个?星期|上礼拜|(?i:\blast\s+week\b))", text):
        this_monday = reference_date - timedelta(days=reference_date.weekday())
        last_monday = this_monday - timedelta(days=7)
        last_sunday = this_monday - timedelta(days=1)
        return last_monday.isoformat(), last_sunday.isoformat(), m.group(1)

    if m := re.search(r"(本周|这周|这个?星期|这礼拜|(?i:\bthis\s+week\b))", text):
        this_monday = reference_date - timedelta(days=reference_date.weekday())
        this_sunday = this_monday + timedelta(days=6)
        return this_monday.isoformat(), this_sunday.isoformat(), m.group(1)

    if m := re.search(r"(今天|今日|(?i:\btoday\b))", text):
        d_str = reference_date.isoformat()
        return d_str, d_str, m.group(1)

    if m := re.search(r"(昨天|昨日|(?i:\byesterday\b))", text):
        d_str = (reference_date - timedelta(days=1)).isoformat()
        return d_str, d_str, m.group(1)

    if m := re.search(r"(前天)", text):
        d_str = (reference_date - timedelta(days=2)).isoformat()
        return d_str, d_str, m.group(1)

    # 最近 / 过去 N 天/周/月/年（支持中英文，如 "最近3个月" / "last 3 months" / "past 7 days"）
    m_recent = re.search(
        r"((?:最近|近|过去)\s*(\d+|[一二两三四五六七八九十]+)\s*(天|日|周|个?星期|个?月|年))"
        r"|(?i:\b((?:last|past)\s+(\d+)\s+(days?|weeks?|months?|years?))\b)",
        text,
    )
    if m_recent:
        if m_recent.group(1):
            raw_recent = m_recent.group(1)
            n = _parse_int_or_cn(m_recent.group(2))
            unit = m_recent.group(3)
        else:
            raw_recent = m_recent.group(4)
            n = int(m_recent.group(5))
            unit = m_recent.group(6).lower()
        if n and n > 0:
            end_str = reference_date.isoformat()
            if unit in ("天", "日") or unit.startswith("day"):
                start_str = (reference_date - timedelta(days=n)).isoformat()
            elif "周" in unit or "星期" in unit or unit.startswith("week"):
                start_str = (reference_date - timedelta(days=n * 7)).isoformat()
            elif "月" in unit or unit.startswith("month"):
                y, mo = _shift_months(reference_date.year, reference_date.month, -n)
                max_d = calendar.monthrange(y, mo)[1]
                start_str = f"{y:04d}-{mo:02d}-{min(reference_date.day, max_d):02d}"
            else:
                y = reference_date.year - n
                max_d = calendar.monthrange(y, reference_date.month)[1]
                start_str = f"{y:04d}-{reference_date.month:02d}-{min(reference_date.day, max_d):02d}"
            return start_str, end_str, raw_recent

    # 4. 整年：2023 年 / 去年 / 今年 / in 2023 / from 2024 / for 2026
    # （纯四位数字必须带"年"或英文时间介词，防止误伤"2048 小游戏"）
    m_year = re.search(
        r"((?<!\d)(?:19|20)\d{2}\s*年(?:度)?|今年|本年|去年|前年"
        r"|(?i:\b(?:last|this)\s+year\b|\b(?:in|from|for|of)\s+(?:19|20)\d{2}\b))",
        text,
    )
    if m_year:
        span = m_year.group(1)
        low = span.lower()
        if low == "last year":
            year = reference_date.year - 1
        elif low == "this year":
            year = reference_date.year
        else:
            year = _resolve_year_prefix(span, reference_date)
        if year:
            return f"{year:04d}-01-01", f"{year:04d}-12-31", span

    return None, None, None


def _resolve_year_prefix(prefix_text: str, reference_date: date) -> Optional[int]:
    s = prefix_text.strip()
    if "今年" in s or "本年" in s:
        return reference_date.year
    if "去年" in s:
        return reference_date.year - 1
    if "前年" in s:
        return reference_date.year - 2
    m4 = re.search(r"((?:19|20)\d{2})", s)
    if m4:
        return int(m4.group(1))
    m2 = re.match(r"^(\d{2})\s*年", s)
    if m2:
        return 2000 + int(m2.group(1))
    return None


def _shift_months(year: int, month: int, delta_months: int) -> Tuple[int, int]:
    total = (year * 12 + (month - 1)) + delta_months
    return total // 12, (total % 12) + 1


def extract_explicit_doc_kinds(raw_query: str, hint_text: str = "") -> Tuple[List[str], List[str]]:
    """从查询中识别明确的目标文件格式，返回 (doc_kinds, matched_phrases)。

    防止把"话题修饰词"误判成格式过滤：如果整个句子符合"用 AI 做 PPT 的工作流"、
    "手机网页怎么做屏幕适配"这种【格式词 + 话题/疑问词】结构，且模型也没有明确指出
    它在找该格式文件，则不触发格式硬过滤。
    """
    if _TOPIC_HEAD_AFTER_FORMAT_PATTERN.search(raw_query):
        return [], []

    search_space = hint_text if hint_text else raw_query
    kinds = []
    phrases = []

    for kind_name, pattern in _FORMAT_RULES:
        m = pattern.search(search_space)
        if not m:
            continue
        # 核验该格式词确实在原始查询中出现
        m_raw = pattern.search(raw_query)
        if not m_raw:
            continue
        # 如果已经命中了更精确的 excel 或 csv，就不再重复塞入宽泛的 spreadsheet
        if kind_name == "spreadsheet" and ("excel" in kinds or "csv" in kinds):
            phrases.append(m_raw.group(0))
            continue
        if kind_name not in kinds:
            kinds.append(kind_name)
        phrases.append(m_raw.group(0))

    return kinds, phrases


def _verify_location(raw_query: str, raw_location: str) -> Optional[str]:
    """核验模型切出的目录位置词确实出自原句，并剥掉末尾的'文件夹/目录'。"""
    loc = (raw_location or "").strip().strip("/")
    if not loc or loc.lower() == "null":
        return None

    for suffix in ("文件夹", "目录", "folder", "directory"):
        if loc.lower().endswith(suffix) and len(loc) > len(suffix):
            loc = loc[: -len(suffix)].strip()

    if not loc or loc.lower() not in raw_query.lower():
        return None
    return loc


def _strip_conditions_from_query(
    raw_query: str,
    time_span: Optional[str],
    format_phrases: List[str],
    location: Optional[str],
) -> str:
    """当规则兜底接管（或模型未剥干净条件词）时，从原句中做减法剥离已转为硬过滤的修饰短语。"""
    cleaned = raw_query

    if location:
        loc_escaped = re.escape(location)
        cleaned = re.sub(
            rf"(?:\bin\s+(?:the\s+)?)?(?:在\s*)?{loc_escaped}\s*(?:文件夹|目录|\bfolder\b|\bdirectory\b)?\s*(?:里|下|中|内)?\s*(?:面)?\s*(?:的)?",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )

    if time_span:
        span_escaped = re.escape(time_span)
        cleaned = re.sub(
            rf"(?:\b(?:modified|edited|updated|created|downloaded|saved|organized|prepared|imported)\b\s*)?"
            rf"(?:\b(?:in|from|on|during)\s+)?{span_escaped}\s*"
            rf"(?:整理|修改|编辑|创建|下载|保存|准备|开具|开)?\s*(?:的)?",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )

    if format_phrases:
        for phrase in sorted(format_phrases, key=len, reverse=True):
            p_esc = re.escape(phrase)
            cleaned = re.sub(
                rf"(?:那份|那个|一份|要填的|用的|相关的|格式的)?\s*{p_esc}\s*"
                rf"(?:文档|文件|表格|资料|格式|网页|页面|版|幻灯片|演示文稿|"
                rf"\b(?:files?|documents?|spreadsheets?|docs?|web\s*pages?|pages?|slides?|presentations?)\b)?",
                " ",
                cleaned,
                flags=re.IGNORECASE,
            )

    cleaned = re.sub(r"(?i)^\s*(?:的|里|中|有关|关于|相关|\b(?:for|about|of|in|on)\b)\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\s*(?:的|里|\b(?:for|about|of|in|on)\b)\s*$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# 剥除时间/格式/目录条件后，若只剩下空串、限定量词（"所有/全部"）或泛指"文件载体"的空壳词
# （注意绝不含"发票/合同/简历"等具体业务体裁），说明用户本意就是按硬条件列举文件
# （如"个人技术文档输出里的 HTML 网页"、"所有的 Excel 表格"、"下载文件夹里的文件"）。
_PURE_CONTAINER_TOPIC_PATTERN = re.compile(
    r"(?i)^(?:(?:所有|全部|这些|那些|我的|\b(?:all|my|the|these|those)\b)\s*)?"
    r"(?:文件|文档|资料|材料|网页|页面|表格|数据表|电子表格|幻灯片|演示文稿|纯文本|文本|"
    r"files?|documents?|docs?|web\s*pages?|pages?|spreadsheets?|slides?|presentations?)?$"
)


def _is_pure_filter_topic(stripped_topic: str) -> bool:
    s = (stripped_topic or "").strip()
    return not s or _PURE_CONTAINER_TOPIC_PATTERN.match(s) is not None


_SYSTEM_PROMPT = (
    "你是本地文件搜索的查询切分助手。请从用户的搜索词中切出原句里出现的过滤词（不改写、不换算日期，原样摘抄原词；没有就填空字符串 \"\"）：\n"
    "- time_text：原句中的时间限定词（如 \"2025年1月\"、\"去年第四季度\"、\"上个月\"、\"去年夏天\"；没有填 \"\"）。\n"
    "- format_text：只有用户明确要找某种文件格式（如 \"Excel 表格\"、\"Word 文档\"、\"pdf\"、\"那个网页\"）时摘抄该格式词；若只是讨论话题（如\"用 AI 做 PPT 的工作流\"、\"手机网页适配\"）或是内容体裁（笔记/资料/方案/简历/合同/发票/申请表），必须填 \"\"。\n"
    "- folder_text：只有明确限定存放在哪个文件夹/目录（如 \"报销相关文件夹里的团建资料\" -> \"报销相关\"，\"个人技术文档输出里 React Native 相关的文档\" -> \"个人技术文档输出\"）时摘抄目录名；否则填 \"\"。\n"
    "- topic_query：从原句中删掉上述过滤词和连接词（如\"里的/用的/整理的\"）后剩下的核心检索词，不添词、不改同义词；若无过滤词则原样照抄原句。"
)


def parse_search_query(
    query: str,
    reference_date: Optional[date] = None,
    llm_base_url: Optional[str] = None,
    llm_model: str = DEFAULT_LLM_MODEL,
) -> ParsedQuery:
    """解析搜索查询中的时间、格式、位置过滤条件与核心检索词。"""

    raw_query = query.strip()
    if not raw_query:
        return ParsedQuery(raw_query=query, topic_query=query, parser_status="disabled")

    ref_date = reference_date or date.today()
    base_url = (
        llm_base_url
        or os.environ.get("STEWARD_LLM_BASE_URL")
        or DEFAULT_LLM_BASE_URL
    )

    started_at = time.monotonic()
    llm_parsed = None
    status = "ok"

    http_client = httpx.Client(
        trust_env=False,
        timeout=httpx.Timeout(timeout=5.0, connect=0.5),
    )
    client = OpenAI(
        base_url=base_url,
        api_key="no-key-required",
        http_client=http_client,
        max_retries=0,
    )

    try:
        resp = client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": raw_query},
            ],
            temperature=0.0,
            max_tokens=120,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "query_slots", "schema": _RESPONSE_SCHEMA},
            },
        )
        llm_parsed = json.loads(resp.choices[0].message.content)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        status = "fallback_offline"
    except Exception:
        status = "fallback_error"
    finally:
        http_client.close()

    elapsed = time.monotonic() - started_at

    # 1. 时间解析：优先在模型切出的 time_text 上解析，未覆盖时用整句确定性日历引擎兜底
    llm_time_text = (llm_parsed.get("time_text") or "").strip() if llm_parsed else ""
    date_from, date_to, matched_time_span = None, None, None
    if llm_time_text and llm_time_text in raw_query:
        date_from, date_to, matched_time_span = resolve_time_expression(llm_time_text, ref_date)
    if not date_from and not date_to:
        date_from, date_to, matched_time_span = resolve_time_expression(raw_query, ref_date)

    date_type = "file" if (date_from or date_to) and _FILE_TIME_ACTION_PATTERN.search(raw_query) else "auto"

    # 2. 格式解析：结合模型切出的 format_text 与整句显式格式核验
    llm_format_text = (llm_parsed.get("format_text") or "").strip() if llm_parsed else ""
    doc_kinds, matched_format_phrases = extract_explicit_doc_kinds(raw_query, hint_text=llm_format_text)
    if not doc_kinds:
        doc_kinds, matched_format_phrases = extract_explicit_doc_kinds(raw_query)

    # 3. 目录位置解析：优先用模型语义识别（可覆盖无"文件夹"字样的句式，如"个人技术文档输出里..."），
    #    离线或异常时回退显式"XX文件夹/目录"规则
    location = None
    if llm_parsed:
        location = _verify_location(raw_query, llm_parsed.get("folder_text") or "")
    if location is None and status != "ok":
        m_folder = _EXPLICIT_FOLDER_PATTERN.search(raw_query)
        if m_folder:
            location = _verify_location(raw_query, m_folder.group(1))

    has_any_filter = bool(date_from or date_to or doc_kinds or location)

    # 4. 生成核心检索词 topic_query：
    #    - 没有任何过滤条件时，100% 锁定原始 query；
    #    - 有过滤条件时，确定性剥除已转成硬过滤的时间/格式/位置词，避免模型漏剥或乱改；
    #    - 若剥完条件词后只剩空串或泛指容器词（如"文件/网页/表格"），标记 is_pure_filter=True。
    is_pure_filter = False
    if not has_any_filter:
        topic_query = query
    else:
        rule_stripped = _strip_conditions_from_query(
            raw_query, matched_time_span, matched_format_phrases, location
        )
        llm_topic = (llm_parsed.get("topic_query") or "").strip() if llm_parsed else ""
        if _is_pure_filter_topic(rule_stripped) and _is_pure_filter_topic(llm_topic):
            is_pure_filter = True
            topic_query = ""
        elif rule_stripped and rule_stripped != raw_query:
            topic_query = rule_stripped
        elif llm_topic and llm_topic in raw_query and not _is_pure_filter_topic(llm_topic):
            topic_query = llm_topic
        elif _is_pure_filter_topic(rule_stripped) and rule_stripped != raw_query:
            is_pure_filter = True
            topic_query = ""
        else:
            topic_query = rule_stripped or query

    return ParsedQuery(
        raw_query=query,
        topic_query=topic_query,
        date_from=date_from,
        date_to=date_to,
        date_type=date_type,
        doc_kinds=doc_kinds,
        location=location,
        is_pure_filter=is_pure_filter,
        parser_status=status,
        parse_seconds=elapsed,
    )
