"""文档结构化元数据提取与归一化（零模型依赖，纯确定性规则）。

为什么单独拆出这一层：
1. 语义检索（向量 + FTS + Reranker）擅长理解"内容讲了什么"，但天生算不准
   硬性边界条件——比如"2025年下半年"（模型不知道 8 月属于下半年）、"Excel 表格"
   （同话题 PDF 太多时会把表格挤出候选池）、"某个文件夹下"。这类正交的客观属性
   必须提前存成结构化字段，搜索时用 SQL 做精确过滤。
2. 这一层完全不依赖本地 LLM（llama-server），建索引或打开旧数据库回填时都能
   在毫秒级完成，也没有小模型自由发挥带来的"幻觉日期"。
3. 兼顾跨用户通用性：不针对某一种特定文件（比如只认发票）写死，而是按人类文档
   通用的日期结构分三层提取业务日期（content_date），同时保留文件系统的修改时间
   （file_mtime）和创建时间（file_ctime），供搜索端区分"单据/业务日期"与"文件操作时间"。
"""

import calendar
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class DocumentMetadata:
    """单个文件对应的结构化过滤元数据（与 documents 表一对一）。"""

    doc_kind: str
    extension: str
    page_count: Optional[int]
    file_mtime: str
    file_ctime: Optional[str]
    content_date: Optional[str]
    content_date_source: Optional[str]
    effective_date: str
    dir_path: str


# 把细碎的扩展名映射成符合用户直觉的"文档形态大类"（doc_kind）。
# 粒度介于太粗的 basic_type='document' 和太碎的具体后缀之间：
# 用户搜"Word 文档"时希望能同时命中 .docx 和 .doc；搜"Excel 表格"时能命中 .xlsx/.xls/.csv。
# 同时表里仍保留原始 extension，用户点名具体后缀（如"那份 csv"、"json 文件"）也能精确筛。
_EXTENSION_TO_KIND = {
    ".pdf": "pdf",
    ".docx": "word",
    ".doc": "word",
    ".rtf": "word",
    ".odt": "word",
    ".pages": "word",
    ".xlsx": "spreadsheet",
    ".xls": "spreadsheet",
    ".csv": "spreadsheet",
    ".tsv": "spreadsheet",
    ".numbers": "spreadsheet",
    ".ods": "spreadsheet",
    ".pptx": "presentation",
    ".ppt": "presentation",
    ".key": "presentation",
    ".odp": "presentation",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".log": "text",
    ".html": "web",
    ".htm": "web",
    ".mhtml": "web",
    ".json": "data",
    ".jsonl": "data",
    ".yaml": "data",
    ".yml": "data",
    ".toml": "data",
    ".xml": "data",
    ".ini": "data",
    ".cfg": "data",
    ".sql": "data",
}

# macOS 用户主目录下的系统默认顶层容器目录。
# 在做"某文件夹里的..."硬过滤时保留它们（用户可能会搜"Downloads 里的文件"）；
# 但在做粗筛路径词打分（_path_search）时，如果下面还有子目录就跳过这一层前缀，
# 否则任何包含英文词 "document" 的查询都会给 ~/Documents 下全部几百个文件白加目录分。
_OS_ROOT_BUCKETS = {"documents", "downloads", "desktop"}

# macOS 中文界面下 Finder 显示的目录名与真实磁盘英文目录名的常见对应关系。
# 用户看着 Finder 搜"下载文件夹里的..."或"桌面上的..."时，磁盘路径其实是 Downloads / Desktop。
LOCATION_ALIASES = {
    "下载": "downloads",
    "文稿": "documents",
    "桌面": "desktop",
}

# ===== 通用业务日期（content_date）提取规则 =====

# 空白填写模板/样例文件通常印着举例用的假日期（如签证申请表模板里的"2024/08/01"），
# 不是真实的业务发生日期，不能当成这份文件的日期。
_TEMPLATE_FILENAME_PATTERN = re.compile(r"(?i)(?:模板|模版|template|sample)")

# 第 1 层：Markdown / 文本开头的 YAML Frontmatter 日期声明（常见于博客、笔记、Hugo/Hexo 文档）。
_FRONTMATTER_BLOCK_PATTERN = re.compile(r"\A---\s*\n(.*?\n)---\s*\n", re.DOTALL)
_FRONTMATTER_DATE_PATTERN = re.compile(
    r"(?im)^(?:date|created|publish_date)\s*:\s*['\"]?((?:19|20)\d{2})[-/.](\d{1,2})[-/.](\d{1,2})"
)

# 第 2 层：通用单据 / 合同 / 报告 / 证明中的显式业务日期标签（同时覆盖中文与英文账单/收据/报告）。
# 注意英文不直接匹配全文任意行首的裸 "date:"（长篇技术教程正文的示例代码块里常写 "date: 2014-05-01"，
# 真正的 Markdown 顶部 Frontmatter 已由第 1 层专门处理），而是匹配明确的业务复合标签。
_POSITIVE_DATE_LABEL_PATTERN = re.compile(
    r"(?:开票|填开|交易|账单|消费|乘车|航班|入住|离店|签订|签署|签约|签发|出具|"
    r"报告|检查|检验|体检|采样|送检|生效|成文|印发|发布|申请|填表|制表|打印|收据|入账|落款)\s*日期"
    r"|(?i:\b(?:invoice|issue|billing|statement|transaction|report|effective|signed|order|receipt)\s+date\b)"
)

# 明确排除的"非文档产生日"标签：中英文的人物生日、证件有效期、账单到期日、行程起止预定期限等。
# 真实案例：身份证上的"1993-08-07"（出生）和"2042-10-17"（有效期至）、申请表里的"预定逗留日期"、
# 英文证件/账单里的"Date of Birth" / "Expiration Date" / "Due Date"，都不是文档本身的产生日期。
_NEGATIVE_DATE_CONTEXT_PATTERN = re.compile(
    r"(?:出生|生日|有效|失效|到期|截止|毕业|入学|参加工作|入职|起止|逗留|停留|往返|出发)"
    r"|(?i:\b(?:birth|dob|expir\w*|valid\s*(?:until|thru|through)|due)\b)"
)

_EN_MONTH_MAP = {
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

_EN_MONTH_NAMES = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

# 匹配中英文公历年月日：
# 1. 数字与中文格式："2025年02月07日"、"2025-02-07"、"2025/02/07"、"2025.02.07"
# 2. 美式英文月份："October 15, 2025"、"Oct. 03, 2025"
# 3. 英式英文月份："15 October 2025"、"03 Oct 2025"
_DATE_VALUE_PATTERN = re.compile(
    rf"(?<!\d)(?:"
    rf"((?:19|20)\d{{2}})\s*(?:年\s*(\d{{1,2}})\s*月\s*(\d{{1,2}})\s*日?|[-/.](\d{{1,2}})[-/.](\d{{1,2}}))"
    rf"|(?i:({_EN_MONTH_NAMES})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+((?:19|20)\d{{2}}))"
    rf"|(?i:(\d{{1,2}})(?:st|nd|rd|th)?\s+({_EN_MONTH_NAMES})\.?,?\s+((?:19|20)\d{{2}}))"
    rf")(?!\d)"
)

# 第 3 层：文件名自带的显式日期（如 "20250609 周资料.pdf"、"2024-11-15_会议纪要.md"、
# 或末尾带导出时间戳 "xxx_20241206182631.pdf"）。
_FILENAME_SEP_DATE_PATTERN = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_.](\d{2})[-_.](\d{2})(?!\d)")
_FILENAME_COMPACT_DATE_PATTERN = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?:\d{6})?(?!\d)")


def normalize_valid_ymd(year, month, day) -> Optional[str]:
    """校验年月日是否为真实存在的公历日期，合法则返回 YYYY-MM-DD，否则返回 None。"""

    try:
        y, m, d = int(year), int(month), int(day)
    except (TypeError, ValueError):
        return None
    if not (1970 <= y <= 2099 and 1 <= m <= 12):
        return None
    max_day = calendar.monthrange(y, m)[1]
    if not (1 <= d <= max_day):
        return None
    return f"{y:04d}-{m:02d}-{d:02d}"


def format_ns_to_local_date(timestamp_ns: int) -> str:
    """把纳秒时间戳（stat.st_mtime_ns）转成本地时区的 YYYY-MM-DD。

    必须用本地时区而不是 UTC：用户认知里的"12月6日保存的文件"是按北京时间算的，
    北京时间凌晨 1 点在 UTC 里还是前一天晚上，用 UTC 会差一天。
    """

    return datetime.fromtimestamp(timestamp_ns / 1_000_000_000).strftime("%Y-%m-%d")


def format_sec_to_local_date(timestamp_sec: Optional[float]) -> Optional[str]:
    """把秒级浮点时间戳（如 macOS stat.st_birthtime）转成本地时区 YYYY-MM-DD。"""

    if timestamp_sec is None or timestamp_sec <= 0:
        return None
    return datetime.fromtimestamp(timestamp_sec).strftime("%Y-%m-%d")


def classify_doc_kind(path, basic_type: Optional[str]) -> str:
    """根据路径后缀与 Week 1 基础类型，归类为用户直觉的 doc_kind。"""

    if basic_type == "project":
        return "project"
    suffix = Path(path).suffix.lower()
    if suffix in _EXTENSION_TO_KIND:
        return _EXTENSION_TO_KIND[suffix]
    if basic_type in ("code", "image", "media", "archive", "executable", "document"):
        return basic_type
    return basic_type or "unknown"


def derive_dir_path(resolved_path) -> str:
    """提取文件所在父目录的干净相对路径（去掉 /Users/<用户名>/ 或 /Volumes/<卷名>/ 前缀）。

    保留从主目录顶层文件夹（如 Documents、Downloads）到最深层子目录的完整链路，
    既不暴露系统用户名导致误匹配，又克服了原来只截路径最后 3 段的深度限制。
    """

    parent = Path(resolved_path).parent
    home = Path.home()
    try:
        rel = parent.relative_to(home)
        return "" if str(rel) == "." else rel.as_posix()
    except ValueError:
        pass

    parts = parent.parts
    # 外置卷：/Volumes/<卷名>/子目录/... -> 卷名本身已存在 documents.volume_label，这里留卷内路径
    if len(parts) >= 3 and parts[1] == "Volumes":
        return "/".join(parts[3:])
    # 跨机器快照兼容：/Users/<其他用户名>/子目录/...
    if len(parts) >= 3 and parts[1] == "Users":
        return "/".join(parts[3:])
    return str(parent).lstrip("/")


def searchable_folder_text(dir_path: str, volume_label: Optional[str] = None) -> str:
    """生成供 _path_search（粗筛路径打分）使用的目录文本（小写）。

    当文件位于 ~/Documents/报销相关/... 这类多层目录下时，剥掉最外层的通用系统容器名
    （documents/downloads/desktop），避免搜英文 "document" 时全库白拿目录分；
    但如果文件直接躺在 ~/Downloads 根下（没有子目录），则保留 "downloads"。
    外置盘额外拼上卷名，方便搜盘名时召回。
    """

    parts = [p for p in (dir_path or "").lower().split("/") if p]
    if len(parts) > 1 and parts[0] in _OS_ROOT_BUCKETS:
        parts = parts[1:]

    if volume_label and volume_label != "本机":
        parts.insert(0, volume_label.lower())
    return "/".join(parts)


def _match_to_ymd(dm: re.Match) -> Optional[str]:
    """把 _DATE_VALUE_PATTERN 命中的三种日期格式（数字/中文、美式英文、英式英文）统一转为 YYYY-MM-DD。"""
    if dm.group(1):
        return normalize_valid_ymd(
            dm.group(1),
            dm.group(2) or dm.group(4),
            dm.group(3) or dm.group(5),
        )
    if dm.group(6):
        month = _EN_MONTH_MAP.get(dm.group(6).lower().rstrip("."))
        return normalize_valid_ymd(dm.group(8), month, dm.group(7))
    if dm.group(9):
        month = _EN_MONTH_MAP.get(dm.group(10).lower().rstrip("."))
        return normalize_valid_ymd(dm.group(11), month, dm.group(9))
    return None


def extract_content_date(path, full_text: str = "") -> Tuple[Optional[str], Optional[str]]:
    """从文档正文或文件名中提取明确的业务日期，返回 (YYYY-MM-DD, 来源标识) 或 (None, None)。

    遵循"宁缺毋滥"原则：只提取有明确结构依据的文档日期，绝不盲目抓取正文里的普通年份，
    防止把教材例题年份、证件出生日期/有效期误当成文档时间。
    """

    stem = Path(path).stem
    if _TEMPLATE_FILENAME_PATTERN.search(stem):
        return None, None

    text = full_text or ""

    # 第 1 层：YAML Frontmatter 元数据声明
    fm_match = _FRONTMATTER_BLOCK_PATTERN.match(text)
    if fm_match:
        date_match = _FRONTMATTER_DATE_PATTERN.search(fm_match.group(1))
        if date_match:
            ymd = normalize_valid_ymd(date_match.group(1), date_match.group(2), date_match.group(3))
            if ymd:
                return ymd, "frontmatter"

    # 第 2 层：通用单据 / 合同 / 报告中的显式日期标签
    if text:
        for label_match in _POSITIVE_DATE_LABEL_PATTERN.finditer(text):
            # 防止 "Expiration Date" / "Due Date" 里的 "Date:" 行首模式或后缀被当成正向标签
            label_prefix = text[max(0, label_match.start() - 16) : label_match.end()]
            if _NEGATIVE_DATE_CONTEXT_PATTERN.search(label_prefix):
                continue

            # PDF 表格提取时，栏目名和右侧/下方的单元格内容之间可能隔着邻近单元格文字
            # （实测电子发票中"开票日期："与实际日期之间常隔着"深圳市税务局"，距离 5~25 字），
            # 因此向后看 80 个字符的窗口；但中间一旦出现另一个"日期"标签或排除词就立刻停下，
            # 防止像申请表那样跨行抓到下一栏"预定逗留日期"的值。
            window = text[label_match.end() : label_match.end() + 80]
            for dm in _DATE_VALUE_PATTERN.finditer(window):
                between = window[: dm.start()]
                if (
                    "日期" in between
                    or re.search(r"(?i)\bdate\b", between)
                    or _NEGATIVE_DATE_CONTEXT_PATTERN.search(between)
                ):
                    break
                ymd = _match_to_ymd(dm)
                if ymd:
                    return ymd, "labeled_date"

        # 短单据分栏兜底：个别单页电子票据/证明中，PDF 分栏导致"开票日期："标题块与数值块
        # 间距超过 80 字。若全文不超过 3000 字、确实出现了正向日期标签、且全文除排除项外
        # 只有唯一一个合法年月日，则无歧义地采纳该日期。
        if len(text) <= 3000 and _POSITIVE_DATE_LABEL_PATTERN.search(text):
            unique_dates = set()
            for dm in _DATE_VALUE_PATTERN.finditer(text):
                prefix = text[max(0, dm.start() - 24) : dm.start()]
                if _NEGATIVE_DATE_CONTEXT_PATTERN.search(prefix):
                    continue
                ymd = _match_to_ymd(dm)
                if ymd:
                    unique_dates.add(ymd)
            if len(unique_dates) == 1:
                return next(iter(unique_dates)), "labeled_date"

    # 第 3 层：文件名中的显式日期（正文没有单据日期时兜底；若正文已有单据日期，上面已优先返回，
    # 避免像电子发票"20250704下载、实际0703开票"那样被下载时间戳覆盖真实开票日）。
    for pattern in (_FILENAME_SEP_DATE_PATTERN, _FILENAME_COMPACT_DATE_PATTERN):
        for fm in pattern.finditer(stem):
            ymd = normalize_valid_ymd(fm.group(1), fm.group(2), fm.group(3))
            if ymd:
                return ymd, "filename"

    return None, None


def build_document_metadata(
    resolved_path,
    basic_type: Optional[str],
    mtime_ns: int,
    birthtime_sec: Optional[float] = None,
    full_text: str = "",
    page_count: Optional[int] = None,
) -> DocumentMetadata:
    """汇总文件系统属性与提取正文，构造完整的 DocumentMetadata。"""

    path_obj = Path(resolved_path)
    extension = "" if basic_type == "project" else path_obj.suffix.lower()
    doc_kind = classify_doc_kind(path_obj, basic_type)
    file_mtime = format_ns_to_local_date(mtime_ns)
    file_ctime = format_sec_to_local_date(birthtime_sec)
    content_date, content_date_source = extract_content_date(path_obj, full_text)
    effective_date = content_date or file_mtime
    dir_path = derive_dir_path(path_obj)

    return DocumentMetadata(
        doc_kind=doc_kind,
        extension=extension,
        page_count=page_count,
        file_mtime=file_mtime,
        file_ctime=file_ctime,
        content_date=content_date,
        content_date_source=content_date_source,
        effective_date=effective_date,
        dir_path=dir_path,
    )
