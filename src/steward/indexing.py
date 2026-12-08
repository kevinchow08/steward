"""串联扫描、分类、文本提取、分段、embedding 和 SQLite 持久化。"""

import re
import time
from collections import defaultdict
from pathlib import Path

from steward import scan
from steward.paths import IGNORE_FILE_PATH
from steward.classifiers import rule_based
from steward.chunking import chunk_tabular_text, chunk_text
from steward.document_index import DEFAULT_DB_PATH, DocumentIndex
from steward.extractors import (
    SUPPORTED_EXTENSIONS,
    _sample_evenly,
    extract_text,
    format_sample_note,
    spread_sample_text,
)
from steward.monitor import ResourceMonitor


# extractors.py 里表格类提取器实际会用到的名字（.py/xlsx/xls）——用来判断
# 一次提取出来的文本要不要走 chunk_tabular_text()（每个 chunk 带表头）而不是
# 走 chunk_text()（普通文章式切分，表格数据切到中间会脱离列名上下文，见
# chunk_tabular_text() 的注释）。不用完整字符串相等判断，是因为 .xls 那边
# 真实混着好几种子格式，提取器名字带着括号里的具体说明（比如
# "openpyxl(伪装成xls的xlsx)"），用 startswith/包含判断能一次覆盖这些变体，
# 不用把每一种具体写法都硬编码进来。
def _is_tabular_extractor(extractor_name):
    if not extractor_name:
        return False
    return (
        extractor_name == "python-csv"
        or extractor_name.startswith("openpyxl")
        or extractor_name.startswith("xlrd")
        or "SpreadsheetML" in extractor_name
    )


# 把"切块/关键词索引落库"与"计算向量（Embedding）"两件事彻底解耦成两档阈值：
# 1. 切块落库上限 MAX_STORED_CHUNKS_PER_DOCUMENT = 5000（约 350 万~400 万字符，相当于 5~6 本厚书合集）：
#    所有正常的人类文档、电子书（如 58 万字的《Bogleheads》~900 段）、长篇周资料（84 万字 ~1200 段）
#    都会 100% 完整切块写入 chunks 表和 chunks_fts 全文关键词表——既保证关键词检索绝不漏页，也保证
#    后续 RAG 问答读取命中段前后的相邻段落（chunk_index ± 1）时页码与上下文严丝合缝、不跳段；
#    只有像 118MB conversations.json（单文件切出 9 万+ 段）这种百兆级原始备份才由 5000 兜底拦住，
#    避免单份机器日志把 SQLite FTS5 trigram 索引撑大几百 MB。
# 2. 向量计算上限区分"正式文档"与"原始导出/日志"：
#    - 人类正式文档 MAX_EMBED_CHUNKS_FORMAL = 2000（约 150 万字符，够装两到三本厚书，全量算向量）；
#    - 原始导出备份（.json/.jsonl/.log）MAX_EMBED_CHUNKS_RAW = 500（即使存了 5000 段供关键词查，
#      也只均匀挑 500 段跑 bge-m3 向量推理，防止单份大 JSON 拖慢整轮建索引）。
MAX_STORED_CHUNKS_PER_DOCUMENT = 5000
MAX_EMBED_CHUNKS_FORMAL = 2000
MAX_EMBED_CHUNKS_RAW = 500
RAW_LOG_EXTENSIONS = {".json", ".jsonl", ".log"}

# 单文件超大机器产物的正文提取防御阈值：
# 1. 零散源码文件（.js/.ts/.css/.py 等，排除 .json）超过 1 MB：人类手写的独立脚本极少超过 1 MB，
#    真实撞过的坑是客户端导出工具生成的 31 个 5~33 MB 巨型 .js 数据包，一口气吃掉 9 万段碎片
#    和 60 分钟向量化耗时；超过该阈值只登记元数据（按文件名仍可搜到），跳过切块与向量化。
# 2. 运行日志（.log）或命名明显的机器清单 JSON（manifest / source-files / hashes / telemetry 等）
#    超过 2 MB：同样只登记元数据、不做切块与向量化（保留普通聊天备份 conversations.json 的兜底能力）。
MAX_CODE_EXTRACT_BYTES = 1 * 1024 * 1024
MAX_MACHINE_DATA_EXTRACT_BYTES = 2 * 1024 * 1024
_MACHINE_JSON_NAME_PATTERN = re.compile(
    r"(?i)(?:manifest|source[-_]?files|hashes|lock|telemetry|trace|bundle)"
)
_NOISE_DIR_CHUNK_ALERT_THRESHOLD = 2000


def _should_skip_oversized_content(file_path, size_bytes, basic_type):
    """判断单个大文件是否属于不值得切块和算向量的机器生成产物，返回跳过原因字符串或 None。"""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if basic_type == "code" and suffix != ".json" and size_bytes > MAX_CODE_EXTRACT_BYTES:
        return f"超大源码/打包产物（{size_bytes / (1024 * 1024):.1f}MB > 1MB）"

    if suffix == ".log" and size_bytes > MAX_MACHINE_DATA_EXTRACT_BYTES:
        return f"超大运行日志（{size_bytes / (1024 * 1024):.1f}MB > 2MB）"

    if suffix in {".json", ".jsonl"} and size_bytes > MAX_MACHINE_DATA_EXTRACT_BYTES:
        if _MACHINE_JSON_NAME_PATTERN.search(path.stem):
            return f"超大机器清单 JSON（{size_bytes / (1024 * 1024):.1f}MB > 2MB）"

    return None

# extraction.text 本身（不是切出来的 chunk，是完整原始提取文本）超过这个字符数，
# 落库前用 spread_sample_text() 压缩一份代表性摘要再存——管的是数据库体积，
# 跟上面的 chunk 数量上限是两件独立的事：chunk 上限只影响送去 embedding 的
# 那批 chunk，不改 extraction.text 本身；这份原文不管 chunk 有没有被抽样，
# 都会原封不动整份写进 extractions.full_text，真实撞过的例子是一份 118MB 的
# JSON 聊天记录导出文件，不加这道兜底的话会原样存进数据库，tagging 那边读
# full_text 做摘要时也要在这坨超大文本里操作。这一步必须放在切分完成之后——
# chunk_text()/chunk_tabular_text() 要用完整原文切，才能保证切出来的 chunk
# 覆盖全篇（这正是上面 MAX_CHUNKS_PER_DOCUMENT 抽样能做到"均匀覆盖全文"的
# 前提），如果在切分前就先压缩原文，chunk 就只能覆盖被压缩剩下的那一小段，
# 覆盖面反而变差。300 万字符是参考真实语料定的：目前见过最大的两份合法长文档
# （一本书、一份周资料 PDF）原文分别约 56 万、92 万字符，这个阈值留了比它们
# 都宽松的余量，只拦住真正离谱的极端情况，不是精确算出来的。
STORED_TEXT_SAMPLE_THRESHOLD = 3_000_000


def build_index(
    target_dir,
    embedder,
    db_path=DEFAULT_DB_PATH,
    force=False,
    reextract_suffixes=(),
    ignore_file=IGNORE_FILE_PATH,
):
    """为一个目录建立本地 document 内容索引，支持增量（内容没变的文件跳过重新
    处理）和多目录/多盘共享同一个数据库（见 document_index.py 的 DEFAULT_DB_PATH
    注释）。

    embedder 由调用方传入，避免这个函数偷偷加载模型；这样模型加载、
    索引范围和数据库路径都由 CLI 或上层业务明确控制。

    force：默认 False，走增量。传 True 会让下面的"已经是最新"判断直接失效
    （不去查数据库，当成从来没处理过），所有文件不管内容变没变都重新提取/
    分段/向量化一遍。跟 tag 命令的 --force 是同一个用途——每当"处理逻辑本身"
    变了（比如这次新加的 chunks_fts 关键词索引，是靠 save_document_content()
    才会写入的，老数据在增量判断下会一直跳过、永远补不上这个新索引），就需要
    这个开关强制全部重新走一遍，不能指望增量判断自己发现"逻辑变了"。

    reextract_suffixes：只对这些后缀的文件忽略增量判断，比如 {".pdf"}。
    跟 force 是同一件事，范围更小：PDF 接入按页 OCR 之后，已经入库的 PDF
    内容没变、会一直被跳过，需要补做一次；但没必要为此把上千份别的文档
    也重新向量化一遍。重新提取之后 extractions.created_at 会更新，下次跑
    tag 时这些文档会被增量判断识别出来，自动重新打标签。
    """

    reextract_suffixes = {s.lower() if s.startswith(".") else f".{s.lower()}" for s in reextract_suffixes}

    # 必须 .resolve()，不能只 .expanduser()——upsert_document() 存文件路径时用的
    # 是 .resolve()（会穿透软链接），如果这里不一致，幽灵清理那步拿去做路径前缀
    # 匹配时会完全对不上、静默失效（真实踩过：macOS 的 /tmp 实际是指向
    # /private/tmp 的软链接，两种写法解析出来的字符串不一样，用没 resolve 过的
    # target_path 做前缀匹配，一个都匹配不到）。resolve() 在路径不存在时不会
    # 报错（strict=False 是默认行为），所以放在下面的存在性检查之前是安全的。
    target_path = Path(target_dir).expanduser().resolve()
    # 目标目录不可达就直接中止，不要往下走——真实风险场景：外置盘这次没连接，
    # 如果不做这个检查，下面"扫描完成后把没扫到的旧记录标记为不存在"那一步
    # 会把"盘暂时不在线"错误地当成"文件全被删除了"，批量抹掉这个盘底下所有
    # 记录。这个检查必须在动手做任何事之前，越早越好。
    if not target_path.exists():
        raise FileNotFoundError(
            f"目标目录不存在或当前不可达（如果是外置盘，检查一下是不是没连接）: {target_path}"
        )

    rules = rule_based.load_default_rules()
    monitor = ResourceMonitor()
    started_at = time.monotonic()
    stats = {
        "scanned_files": 0,
        "indexed_files": 0,
        "success_files": 0,
        "no_text_files": 0,
        "error_files": 0,
        "unsupported_files": 0,
        "skipped_oversized_files": 0,
        "skipped_unchanged_files": 0,
        "chunk_count": 0,
        "embedded_chunk_count": 0,
        "project_count": 0,
        "removed_files": 0,
        "top_noise_dirs": [],
    }
    dir_chunk_counts = defaultdict(int)

    with DocumentIndex(db_path) as index:
        run_id = index.start_run(embedder.info, target_dir=str(target_path))

        # 增量索引：先查出"在当前 embedding 模型下已经有完整向量"的文件，连同
        # 它们当时的 size/mtime 一起拿出来——扫描到某个文件时，如果路径、大小、
        # 修改时间都跟这里记录的完全一致，说明内容没变过，跳过重新提取/分段/
        # 向量化，只刷新它"这次也扫到了"这个状态。换了一个新的 embedding 模型
        # （get_model_id 返回 None）会让这里返回空字典，所有文件都老实走一遍
        # 完整流程，不会因为"以为没变"而漏处理。
        model_id = index.get_model_id(embedder.info)
        up_to_date = {} if force else index.get_up_to_date_documents(model_id)

        # 代码项目根目录（.git/package.json/pyproject.toml 等标记文件命中的目录）
        # 整体登记成一个"项目"单位，不再逐个源码文件走文档分类那条路——项目内部
        # 动辄成千上万个依赖/构建产物文件，拆开当文档处理既不现实也不准确。
        project_roots = scan.find_project_roots(target_path, ignore_file=ignore_file)
        for project_root in project_roots:
            summary = scan.read_project_summary(project_root)
            document_id = index.upsert_document(project_root, "project", run_id=run_id)
            index.save_project_extraction(document_id, summary)
            stats["project_count"] += 1
        if project_roots:
            print(f"  识别到 {len(project_roots)} 个代码项目，已整体登记，跳过其内部文件。", flush=True)

        for file_path in scan.iter_files(target_path, skip_dirs=project_roots, ignore_file=ignore_file):
            stats["scanned_files"] += 1

            # 提取+分段+向量化几百个文件本身需要真实的几分钟，中途没有任何输出的话
            # 很容易被误认为卡死了（之前真实遇到过）。每处理 25 个文件报一次数，
            # 让人能看出它还在正常往前走。
            if stats["scanned_files"] % 25 == 0:
                print(f"  已扫描 {stats['scanned_files']} 个文件...", flush=True)

            resolved_path = str(Path(file_path).expanduser().resolve())
            file_stat = Path(file_path).stat()

            # 每个扫描到的文件都先登记进 documents 表，带上 Week 1 判断出的 basic_type——
            # 这一步以前放在"是否支持提取"判断之后，导致图片/视频/代码/压缩包这些不支持
            # 内容提取的文件压根没有被写进数据库，后续任何环节（打标签、报告）都看不到
            # 它们存在过，是"安静地遗漏"，不是"明确地跳过"。现在两者分开：登记文件是否
            # 存在、属于什么基础类型，谁都不落下；提取/分段/向量化才是只对支持的格式做。
            result = rule_based.classify_file(file_path, rules)
            document_id = index.upsert_document(
                file_path,
                result["basic_type"],
                run_id=run_id,
            )

            # 当前提取器只处理已支持的后缀；其他文件不写入内容索引（没有正文可提取），
            # 但仍计入报告，避免把"没有处理"误认为"处理成功"。
            if Path(file_path).suffix.lower() not in SUPPORTED_EXTENSIONS:
                stats["unsupported_files"] += 1
                monitor.sample()
                continue

            oversized_reason = _should_skip_oversized_content(
                file_path, file_stat.st_size, result["basic_type"]
            )
            if oversized_reason is not None:
                stats["skipped_oversized_files"] += 1
                if resolved_path in up_to_date:
                    index.clear_document_content(document_id)
                print(
                    f"  [Info] 跳过正文切块 {file_path}：{oversized_reason}（已登记元数据，按文件名仍可搜）",
                    flush=True,
                )
                monitor.sample()
                continue

            cached = up_to_date.get(resolved_path)
            must_reextract = Path(file_path).suffix.lower() in reextract_suffixes
            if not must_reextract and cached is not None and cached == (file_stat.st_size, file_stat.st_mtime_ns):
                stats["skipped_unchanged_files"] += 1
                monitor.sample()
                continue

            extraction = extract_text(file_path)

            if _is_tabular_extractor(extraction.extractor):
                chunks = chunk_tabular_text(extraction.text)
            else:
                chunks = chunk_text(extraction.text)

            if len(chunks) > MAX_STORED_CHUNKS_PER_DOCUMENT:
                original_chunk_count = len(chunks)
                chunks = _sample_evenly(chunks, MAX_STORED_CHUNKS_PER_DOCUMENT)
                print(
                    f"  [Warning] {file_path} 切出 {original_chunk_count} 个片段，"
                    f"超过极端大文件存储上限 {MAX_STORED_CHUNKS_PER_DOCUMENT}，"
                    f"均匀抽样保留 {len(chunks)} 个写入索引。",
                    flush=True,
                )

            suffix = Path(file_path).suffix.lower()
            embed_cap = MAX_EMBED_CHUNKS_RAW if suffix in RAW_LOG_EXTENSIONS else MAX_EMBED_CHUNKS_FORMAL
            if len(chunks) > embed_cap:
                chunks_to_embed = _sample_evenly(chunks, embed_cap)
                print(
                    f"  [Info] {file_path} 共保存 {len(chunks)} 个完整片段（全文关键词可搜），"
                    f"均匀抽样其中 {len(chunks_to_embed)} 个片段生成向量。",
                    flush=True,
                )
            else:
                chunks_to_embed = chunks

            # 落库前的体积兜底：只改 extraction.text 这一份要存进数据库的副本，
            # 上面已经用完整原文切好的 chunk 不受影响。用 spread_sample_text()
            # 而不是简单截断前面一段——截断只会保留最早的内容，跟直接读开头
            # 是同一个问题（tagging 那边的摘要抽取也是同样的顾虑，两处各自
            # 独立调用同一个函数，互不依赖）。
            if extraction.text and len(extraction.text) > STORED_TEXT_SAMPLE_THRESHOLD:
                original_char_count = len(extraction.text)
                sampled_text = spread_sample_text(
                    extraction.text, STORED_TEXT_SAMPLE_THRESHOLD, pieces=50
                )
                extraction.text = f"{format_sample_note(original_char_count)}\n{sampled_text}"
                print(
                    f"  [Warning] {file_path} 原文 {original_char_count} 字符，"
                    f"超过落库上限 {STORED_TEXT_SAMPLE_THRESHOLD}，均匀抽样压缩后"
                    "落库（不影响上面已经切好的 chunk，chunk 仍覆盖完整原文）。",
                    flush=True,
                )

            texts_to_embed = [chunk.text for chunk in chunks_to_embed]
            vectors = embedder.embed_documents(texts_to_embed)
            vector_by_chunk_index = {
                chunk.index: vector
                for chunk, vector in zip(chunks_to_embed, vectors)
            }

            index.save_document_content(
                document_id,
                extraction,
                chunks,
                vectors,
                embedder.info,
                vector_by_chunk_index=vector_by_chunk_index,
            )

            stats["indexed_files"] += 1
            stats[f"{extraction.status}_files"] += 1
            stats["chunk_count"] += len(chunks)
            stats["embedded_chunk_count"] += len(chunks_to_embed)
            dir_chunk_counts[str(Path(resolved_path).parent)] += len(chunks)
            monitor.sample()

        # 幽灵条目清理：target_path 这棵子树下、这次运行没有扫到的旧记录（文件被
        # 删除/改名了），标记为不存在——is_present=0 之后，搜索和标签报告的查询
        # 早就统一在过滤 is_present=1，这一步做完幽灵条目会自动从所有下游消失，
        # 不需要改任何下游查询代码。限定在 target_path 范围内是因为统一数据库下
        # 可能同时存有其它目录/盘的记录，这次运行不能波及它们，见
        # DocumentIndex.mark_missing_as_absent() 的注释。
        removed = index.mark_missing_as_absent(str(target_path), run_id)
        stats["removed_files"] = removed
        stats["top_noise_dirs"] = [
            {"dir": d, "chunks": cnt}
            for d, cnt in sorted(dir_chunk_counts.items(), key=lambda x: x[1], reverse=True)
            if cnt >= _NOISE_DIR_CHUNK_ALERT_THRESHOLD
        ][:5]

        stats["elapsed_seconds"] = time.monotonic() - started_at
        stats.update(monitor.stop())
        index.finish_run(run_id, stats)

    return stats
