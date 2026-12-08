"""document 语义索引的 SQLite 持久化层。

这一层保存文件元数据、提取文本、文本片段和 embedding 向量。
它不负责调用模型，也不负责判断哪些文件最相关。
"""

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from steward.metadata import (
    LOCATION_ALIASES,
    build_document_metadata,
    extract_content_date,
)
# DEFAULT_DB_PATH 现在统一在 steward.paths 里定义（跟模型目录、输出目录放一起，
# 都是"跟安装位置无关的绝对路径"）。这里重新导出一次，保持
# `from steward.document_index import DEFAULT_DB_PATH` 这个老的导入方式不失效。
from steward.paths import DEFAULT_DB_PATH  # noqa: F401


def _utc_now():
    """生成便于写入 SQLite 的 UTC 时间字符串。"""

    return datetime.now(timezone.utc).isoformat()


def _derive_volume_label(resolved_path):
    """从绝对路径推断这个文件躺在哪个盘上。macOS 外置卷统一挂载在
    /Volumes/<卷名>/... 下面；不是这个前缀的，就是内置主硬盘，没有一个专门的
    挂载点路径前缀，统一标成"本机"。这是 macOS 专属的路径约定，以后要上
    Windows/Linux 得换成对应平台的挂载点判断逻辑（比如 Windows 的盘符）。
    """
    parts = resolved_path.parts
    if len(parts) >= 3 and parts[1] == "Volumes":
        return parts[2]
    return "本机"


def _normalize_location_token(location):
    """清洗模型或用户给出的目录位置词，去掉多余的'文件夹/目录'后缀并映射中英文系统目录别名。"""
    loc = str(location).strip().strip("/").lower()
    for suffix in ("文件夹", "目录", "folder", "directory"):
        if loc.endswith(suffix) and len(loc) > len(suffix):
            loc = loc[: -len(suffix)].strip()
    return LOCATION_ALIASES.get(loc, loc)


def _location_matches(loc, dir_path, volume_label):
    """判断文件的目录链路（dir_path）或存储卷标（volume_label）是否命中目标位置词。"""
    dir_lower = dir_path.lower()
    vol_lower = volume_label.lower()

    if "/" in loc:
        full_chain = f"{vol_lower}/{dir_lower}".strip("/") if vol_lower != "本机" else dir_lower
        return loc in full_chain

    segments = [s for s in dir_lower.split("/") if s]
    if vol_lower:
        segments.append(vol_lower)

    if loc.isascii():
        # 英文短词按单词边界或单复数匹配，防止搜 "doc" 目录时误匹配到 "Documents"
        pattern = re.compile(rf"(?<![a-z0-9]){re.escape(loc)}s?(?![a-z0-9])")
        return any(pattern.search(seg) is not None for seg in segments)

    return any(loc in seg for seg in segments)


class DocumentIndex:
    """管理本地 SQLite 索引文件。"""

    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self._create_tables()
        # 打开旧数据库（例如刚升级代码就直接跑 search，还没重跑过 index）时，
        # 自动检查并为历史存量文档补齐一次 document_metadata；已补齐时毫秒级返回 0。
        self.ensure_metadata_populated()

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _create_tables(self):
        """第一次打开数据库时创建所需表；已有表不会被覆盖。"""

        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS index_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                target_dir TEXT,
                model_name TEXT,
                model_dimension INTEGER,
                stats_json TEXT
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL UNIQUE,
                size_bytes INTEGER,
                mtime_ns INTEGER,
                basic_type TEXT,
                volume_label TEXT,
                is_present INTEGER NOT NULL DEFAULT 1,
                last_seen_run_id INTEGER,
                FOREIGN KEY (last_seen_run_id) REFERENCES index_runs(id)
            );

            CREATE TABLE IF NOT EXISTS extractions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL UNIQUE,
                extractor_name TEXT,
                status TEXT NOT NULL,
                error TEXT,
                full_text TEXT NOT NULL DEFAULT '',
                char_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                extraction_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                start_offset INTEGER NOT NULL,
                end_offset INTEGER NOT NULL,
                UNIQUE (extraction_id, chunk_index),
                FOREIGN KEY (extraction_id) REFERENCES extractions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS embedding_models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                normalized INTEGER NOT NULL,
                UNIQUE (model_name, dimension, normalized)
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id INTEGER NOT NULL,
                model_id INTEGER NOT NULL,
                dimension INTEGER NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (chunk_id, model_id),
                FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE,
                FOREIGN KEY (model_id) REFERENCES embedding_models(id) ON DELETE CASCADE
            );

            /* 混合检索用的关键词索引（FTS5 全文检索虚拟表），跟 chunks 表镜像，
               rowid 直接复用 chunks.id，查询时靠这个字段跟 chunks/documents 关联，
               不用额外维护一张映射表。tokenize='trigram'：按三字符一组滑窗匹配，
               不是真正的分词——中文没有空格分词，默认的 unicode61 分词器会把一整句
               话当成一个词，等于没法做关键词匹配；trigram 不需要理解语言，中英文
               都能覆盖，代价是查询词必须至少 3 个字符才能匹配上（真实测过，2 个字
               的查询词一个字符组都凑不出来，天然搜不到——这是设计上的已知代价，
               不是 bug，混合检索的另一路向量检索没有这个长度限制，能接住这类短查询）。
               FTS5 虚拟表不受外键 ON DELETE CASCADE 管辖，chunks 被级联删除时这张表
               不会跟着自动清空，需要在 save_document_content() 里手动同步维护，见那边
               的注释。 */
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize='trigram');

            /* Week 3 新增：打标签引擎核心表结构。这张表最早叫 document_classifications，
               还配了一张 categories 表、一个 category_id 外键，维护一套分类体系，V3
               试了两周后被拿掉了——真实数据反复证明"每份文件收敛到唯一分类"这个目标
               本身跟文件天然多归属、边界模糊的性质冲突，具体过程见
               docs/dynamic_classification_architecture.md。现在这张表只存打标签结果
               （reasoning + 置信度 + 状态），不再关联分类，改名 tagging_results，不留
               "classification"这种名不副实的痕迹；也跟下面 document_tags（文档↔标签
               的多对多桥接表）区分开——那张表是"文档有哪些标签"，这张表是"这个文档打
               标签这件事本身的元数据"，一对一，不是同一件事，别看名字像就以为能合并。 */
            CREATE TABLE IF NOT EXISTS tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tagging_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL UNIQUE,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                reasoning TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS document_tags (
                document_id INTEGER NOT NULL,
                tag_id INTEGER NOT NULL,
                confidence REAL NOT NULL,
                PRIMARY KEY (document_id, tag_id),
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
                FOREIGN KEY (tag_id) REFERENCES tags(id) ON DELETE CASCADE
            );

            /* 搜索用的标签关键词索引——原理跟上面 chunks_fts 完全一样（trigram 分词、
               FTS5 虚拟表），唯一的区别是粒度：chunks_fts 一行对应一个 chunk，这张表
               一行对应一整份文档（rowid 复用 documents.id），存的是这份文档全部标签
               名拼在一起的文字。存在的意义：向量/关键词检索都是按 chunk 粒度算分的，
               一份文档整体的主题如果没有集中体现在某一个 800 字符的 chunk 里，会在
               那两路检索里"隐形"——但这个主题恰恰是打标签时模型看完整篇之后才提炼
               出来的，标签检索能补上这个盲区。同样不受外键 ON DELETE CASCADE 管辖，
               需要在 save_tagging_result() 里手动同步维护。 */
            CREATE VIRTUAL TABLE IF NOT EXISTS document_tags_fts USING fts5(tags_text, tokenize='trigram');

            /* 搜索条件硬过滤用的结构化元数据表（与 documents 一对一，级联删除）。
               独立成表而不是往 documents 表加列，是为了不破坏已有快照库和主线的表结构：
               旧库打开时自动建表，缺数据的行由 ensure_metadata_populated() 从现有
               documents + extractions 表毫秒级回填，无需重新跑向量化。 */
            CREATE TABLE IF NOT EXISTS document_metadata (
                document_id INTEGER PRIMARY KEY,
                doc_kind TEXT NOT NULL,
                extension TEXT NOT NULL DEFAULT '',
                page_count INTEGER,
                file_mtime TEXT NOT NULL,
                file_ctime TEXT,
                content_date TEXT,
                content_date_source TEXT,
                effective_date TEXT NOT NULL,
                dir_path TEXT NOT NULL DEFAULT '',
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_document_metadata_effective_date
                ON document_metadata(effective_date);
            CREATE INDEX IF NOT EXISTS idx_document_metadata_doc_kind
                ON document_metadata(doc_kind);
            """
        )

        self.connection.commit()

    def start_run(self, model_info=None, target_dir=None):
        """记录一次索引任务的开始，返回 run id。

        target_dir：这次运行扫描的根目录，记下来是为了让"幽灵条目清理"能限定
        范围——统一数据库下可能同时存有其它目录/盘的记录，这次运行只应该影响
        它自己扫描的这棵子树，不能全库扫。见 mark_missing_as_absent()。
        """

        model_name = model_info.model_name if model_info else None
        dimension = model_info.dimension if model_info else None

        cursor = self.connection.execute(
            """
            INSERT INTO index_runs
                (started_at, target_dir, model_name, model_dimension)
            VALUES (?, ?, ?, ?)
            """,
            (_utc_now(), target_dir, model_name, dimension),
        )
        self.connection.commit()
        return cursor.lastrowid

    def finish_run(self, run_id, stats):
        """记录索引任务结束时间和统计数据。"""

        self.connection.execute(
            """
            UPDATE index_runs
            SET ended_at = ?, stats_json = ?
            WHERE id = ?
            """,
            (_utc_now(), json.dumps(stats, ensure_ascii=False), run_id),
        )
        self.connection.commit()

    def upsert_document(self, path, basic_type, run_id=None):
        """新增或更新文件元数据，返回 document id。"""

        file_path = Path(path).expanduser().resolve()
        stat = file_path.stat()
        volume_label = _derive_volume_label(file_path)
        birthtime_sec = getattr(stat, "st_birthtime", None)

        self.connection.execute(
            """
            INSERT INTO documents
                (path, size_bytes, mtime_ns, basic_type, volume_label, is_present, last_seen_run_id)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(path) DO UPDATE SET
                size_bytes = excluded.size_bytes,
                mtime_ns = excluded.mtime_ns,
                basic_type = excluded.basic_type,
                volume_label = excluded.volume_label,
                is_present = 1,
                last_seen_run_id = excluded.last_seen_run_id
            """,
            (str(file_path), stat.st_size, stat.st_mtime_ns, basic_type, volume_label, run_id),
        )

        row = self.connection.execute(
            "SELECT id FROM documents WHERE path = ?",
            (str(file_path),),
        ).fetchone()
        document_id = row["id"]

        # 同步维护结构化元数据：增量索引跳过未变化文件时不会再调 save_document_content()，
        # 所以在登记文件这一步先把文件系统属性写入；若该文件此前已从正文抽出过 content_date
        # 或 page_count，则在 ON CONFLICT 更新时保留下来不被冲掉。
        meta = build_document_metadata(
            resolved_path=file_path,
            basic_type=basic_type,
            mtime_ns=stat.st_mtime_ns,
            birthtime_sec=birthtime_sec,
        )
        self.connection.execute(
            """
            INSERT INTO document_metadata
                (document_id, doc_kind, extension, page_count, file_mtime, file_ctime,
                 content_date, content_date_source, effective_date, dir_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(document_id) DO UPDATE SET
                doc_kind = excluded.doc_kind,
                extension = excluded.extension,
                file_mtime = excluded.file_mtime,
                file_ctime = COALESCE(excluded.file_ctime, document_metadata.file_ctime),
                content_date = COALESCE(document_metadata.content_date, excluded.content_date),
                content_date_source = COALESCE(document_metadata.content_date_source, excluded.content_date_source),
                effective_date = COALESCE(document_metadata.content_date, excluded.content_date, excluded.file_mtime),
                dir_path = excluded.dir_path
            """,
            (
                document_id,
                meta.doc_kind,
                meta.extension,
                meta.page_count,
                meta.file_mtime,
                meta.file_ctime,
                meta.content_date,
                meta.content_date_source,
                meta.effective_date,
                meta.dir_path,
            ),
        )
        self.connection.commit()
        return document_id

    def get_up_to_date_documents(self, model_id):
        """返回 {path: (size_bytes, mtime_ns)}，只包含"在当前 embedding 模型下
        已经有完整向量"的文档——供增量索引判断"这个文件要不要跳过重新处理"。

        model_id 为 None（这个模型配置从来没在这个库里用过）时返回空字典，
        代表没有任何文件能被跳过，全部老老实实走一遍完整流程——这是安全的
        默认行为，不会因为"以为没变"而漏处理。

        注意：只覆盖 extractions.status='success' 的文件（真正切过片、生成过
        向量的）。status 是 no_text/error 的文件不会出现在这里，意味着它们
        每次都会被重新提取一遍——这些文件重新提取的成本远低于"切片+向量化"，
        不值得为它们单独再加一层判断逻辑。
        """
        if model_id is None:
            return {}
        cursor = self.connection.execute(
            """
            SELECT DISTINCT d.path AS path, d.size_bytes AS size_bytes, d.mtime_ns AS mtime_ns
            FROM documents d
            JOIN extractions x ON x.document_id = d.id
            JOIN chunks c ON c.extraction_id = x.id
            JOIN embeddings e ON e.chunk_id = c.id
            WHERE e.model_id = ? AND x.status = 'success'
            """,
            (model_id,),
        )
        return {row["path"]: (row["size_bytes"], row["mtime_ns"]) for row in cursor.fetchall()}

    def mark_missing_as_absent(self, target_dir, run_id):
        """把 target_dir 这棵子树下、这次运行没扫到的旧记录标记为不存在
        （is_present=0），返回被标记的行数。

        path = target_dir 本身：目录自己就是一条记录的情况（比如代码项目）。
        path LIKE target_dir/%：目录底下的所有文件。用路径前缀限定范围，
        不能全库扫——统一数据库下可能同时存着其它目录/盘的记录，这次运行
        不能波及它们。

        last_seen_run_id != run_id：upsert_document() 对每个真被扫到的文件
        都会把 last_seen_run_id 刷新成这次的 run_id，所以只要不等于这次的
        run_id，就代表这次扫描没碰到它，判定为消失。

        ESCAPE '\\' + escaped：真实文件夹名字常带 % 或 _（比如"周凯文_住房
        补贴相关"），这两个字符在 SQL LIKE 里是通配符，不转义会被误当成
        通配符匹配到不该匹配的路径。
        """
        prefix = target_dir.rstrip("/")
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE documents
                SET is_present = 0
                WHERE is_present = 1
                  AND (path = ? OR path LIKE ? ESCAPE '\\')
                  AND (last_seen_run_id IS NULL OR last_seen_run_id != ?)
                """,
                (prefix, escaped + "/%", run_id),
            )
            return cursor.rowcount

    def clear_document_content(self, document_id):
        """清空单个文档的正文提取、切片、FTS 关键词和向量，保留 documents 与 document_metadata 登记。

        用途：当某份超大机器产物（如 30MB 打包 .js 或 12MB manifest.json）此前已切块入库、
        后来命中内置防御规则跳过正文切块时，用这个方法把历史残余的数千段碎片与向量清理干净，
        同时保留它在 documents 表里的存在状态（按文件名仍可搜索）。
        """
        with self.connection:
            old_chunk_ids = [
                row["id"] for row in self.connection.execute(
                    """
                    SELECT c.id AS id FROM chunks c
                    JOIN extractions x ON x.id = c.extraction_id
                    WHERE x.document_id = ?
                    """,
                    (document_id,),
                )
            ]
            if old_chunk_ids:
                self.connection.executemany(
                    "DELETE FROM chunks_fts WHERE rowid = ?",
                    [(cid,) for cid in old_chunk_ids],
                )
            self.connection.execute(
                "DELETE FROM extractions WHERE document_id = ?",
                (document_id,),
            )
            return len(old_chunk_ids)

    def prune_absent_documents(self, dry_run=False):
        """物理删除已标记为消失（is_present = 0）的数据库索引记录，并执行 VACUUM 回收磁盘空间。

        不会触碰磁盘上的任何真实文件，只清理数据库里的幽灵记录（例如文件已被删除、改名，
        或被用户加入 ignore.txt 排除）。必须先手动清理不受外键级联管辖的 FTS5 虚拟表
        （chunks_fts 与 document_tags_fts），再删除 documents 行触发其余子表级联删除。
        """
        size_before = self.db_path.stat().st_size if self.db_path.exists() else 0
        absent_doc_ids = [
            row["id"] for row in self.connection.execute(
                "SELECT id FROM documents WHERE is_present = 0"
            ).fetchall()
        ]
        absent_chunk_ids = [
            row["id"] for row in self.connection.execute(
                """
                SELECT c.id AS id FROM chunks c
                JOIN extractions x ON x.id = c.extraction_id
                JOIN documents d ON d.id = x.document_id
                WHERE d.is_present = 0
                """
            ).fetchall()
        ]

        if dry_run:
            return {
                "dry_run": True,
                "removed_documents": len(absent_doc_ids),
                "removed_chunks": len(absent_chunk_ids),
                "size_before_bytes": size_before,
                "size_after_bytes": size_before,
            }

        if absent_doc_ids:
            with self.connection:
                if absent_chunk_ids:
                    self.connection.executemany(
                        "DELETE FROM chunks_fts WHERE rowid = ?",
                        [(cid,) for cid in absent_chunk_ids],
                    )
                self.connection.executemany(
                    "DELETE FROM document_tags_fts WHERE rowid = ?",
                    [(did,) for did in absent_doc_ids],
                )
                self.connection.execute("DELETE FROM documents WHERE is_present = 0")
                # 清理不再被任何文档引用的孤立标签名
                self.connection.execute(
                    "DELETE FROM tags WHERE id NOT IN (SELECT DISTINCT tag_id FROM document_tags)"
                )

        # VACUUM 必须在事务块之外执行；即便 absent_doc_ids 为 0，也能回收此前清理大文件碎片释放出的空闲页。
        self.connection.execute("VACUUM")
        size_after = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "dry_run": False,
            "removed_documents": len(absent_doc_ids),
            "removed_chunks": len(absent_chunk_ids),
            "size_before_bytes": size_before,
            "size_after_bytes": size_after,
        }

    def list_target_dirs(self):
        """返回这个数据库管理过的所有 target_dir（去重、按字符串排序），
        供 refresh 命令决定要对哪些目录做增量刷新，也供 schedule-setup
        生成 launchd 的 WatchPaths 监听列表用。

        target_dir 是 build_index() 里 .resolve() 过的绝对路径字符串（见
        indexing.py），这里直接原样返回，调用方可以直接拿去传给
        build_index() 用，不需要再处理一遍。
        """
        rows = self.connection.execute(
            "SELECT DISTINCT target_dir FROM index_runs WHERE target_dir IS NOT NULL ORDER BY target_dir"
        ).fetchall()
        return [row[0] for row in rows]

    def list_present_paths(self, target_dir=None):
        """列出数据库里当前仍然存在的文档路径（is_present=1）——给
        duplicates.py 的"数据库驱动查重"模式用：候选文件从"重新扫一遍
        文件系统"换成"数据库里已经登记过的文件"，这样可以顺带查出
        跨目录/跨盘的重复（同一份内容既在 A 目录又在 B 目录，各自都建过
        索引），这是每次独立扫描单个目录的模式做不到的。

        target_dir=None：返回全库范围（跨所有已索引的目录/盘）。
        传了 target_dir：只限定这棵子树下的文件，前缀匹配逻辑、转义规则
        跟 mark_missing_as_absent() 完全一样（真实文件夹名常带 % 或 _，
        SQL LIKE 里是通配符，不转义会误匹配）。

        返回一个字符串路径列表，不是 Path 对象——跟 scan.iter_files()
        的产出类型不一样，调用方（duplicates.py）要注意这个差异。
        """
        if target_dir is None:
            rows = self.connection.execute(
                "SELECT path FROM documents WHERE is_present = 1"
            ).fetchall()
            return [row[0] for row in rows]

        prefix = str(target_dir).rstrip("/")
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = self.connection.execute(
            """
            SELECT path FROM documents
            WHERE is_present = 1
              AND (path = ? OR path LIKE ? ESCAPE '\\')
            """,
            (prefix, escaped + "/%"),
        ).fetchall()
        return [row[0] for row in rows]

    def _refresh_metadata_from_content(self, document_id, full_text, page_count=None):
        """当文档完成正文提取（或重提取 OCR）后，只更新跟正文相关的业务日期与页数这几个字段。

        文件级基础属性（doc_kind / extension / file_mtime / dir_path）已经由前面的
        upsert_document() 写好，这里不再重复计算。
        注意这里对 content_date 不用 COALESCE 保留旧值，而是用新提取出的结果直接覆盖：
        比如一份扫描版发票以前没有文字（content_date 是 NULL），这次跑了
        index --reextract pdf 读出了开票日期，effective_date 就会从旧的 file_mtime
        刷新成真正的开票日期。
        """
        doc_row = self.connection.execute(
            "SELECT path FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if doc_row is None:
            return
        content_date, content_date_source = extract_content_date(doc_row["path"], full_text or "")
        self.connection.execute(
            """
            UPDATE document_metadata
            SET page_count = COALESCE(?, page_count),
                content_date = ?,
                content_date_source = ?,
                effective_date = COALESCE(?, file_mtime)
            WHERE document_id = ?
            """,
            (
                page_count,
                content_date,
                content_date_source,
                content_date,
                document_id,
            ),
        )

    def save_project_extraction(self, document_id, full_text):
        """保存一个"项目"单位（代码仓库根目录）的自描述内容（README/package.json 摘要拼接）。

        项目不像文档那样需要切片+embedding（数量少，不用参与向量检索），只需要一份
        "正文"落进 extractions 表，让它能走现有的 tag 报告展示逻辑，不用新建表。
        """
        with self.connection:
            self.connection.execute(
                "DELETE FROM extractions WHERE document_id = ?",
                (document_id,),
            )
            self.connection.execute(
                """
                INSERT INTO extractions
                    (document_id, extractor_name, status, error, full_text,
                     char_count, created_at)
                VALUES (?, ?, 'success', NULL, ?, ?, ?)
                """,
                (document_id, "project_readme", full_text, len(full_text), _utc_now()),
            )
            self._refresh_metadata_from_content(document_id, full_text)

    def save_document_content(
        self,
        document_id,
        extraction,
        chunks,
        vectors,
        model_info,
        vector_by_chunk_index=None,
    ):
        """保存一个文件的提取结果、完整 chunk（含关键词索引）和对应向量。

        支持"全量切块落库 + 子集计算向量"解耦：
        - 不传 vector_by_chunk_index 时（常规文件及旧调用方）：要求 chunks 与 vectors 一一对应；
        - 传了 vector_by_chunk_index（dict: {chunk.index: vector}）时：全部 chunks 完整写入
          chunks 表和 chunks_fts 关键词表（保证全文关键词不漏页、未来 RAG 读取相邻 chunk_index ± 1
          上下文不发生断层），仅对在字典中有向量的 chunk 写入 embeddings 表。

        同一个文件重新索引时，旧的提取结果、chunk 和向量会被级联删除，
        然后写入新版本，避免旧内容残留在搜索结果中。
        """

        if vector_by_chunk_index is None:
            if len(chunks) != len(vectors):
                raise ValueError("chunk 数量和向量数量不一致")
            vector_by_chunk_index = {
                chunk.index: vector for chunk, vector in zip(chunks, vectors)
            }

        model_id = self._get_or_create_model(model_info)

        with self.connection:
            # chunks_fts 是 FTS5 虚拟表，不受外键 ON DELETE CASCADE 管辖——下面
            # "DELETE FROM extractions"会级联删掉旧的 chunks/embeddings，但不会
            # 动 chunks_fts，不手动清理的话，旧 chunk 的关键词索引会变成孤儿数据
            # 一直堆积。必须在级联删除之前先查出旧 chunk id，删掉之后就再也查不到了。
            old_chunk_ids = [
                row["id"] for row in self.connection.execute(
                    """
                    SELECT c.id AS id FROM chunks c
                    JOIN extractions x ON x.id = c.extraction_id
                    WHERE x.document_id = ?
                    """,
                    (document_id,),
                )
            ]
            if old_chunk_ids:
                self.connection.executemany(
                    "DELETE FROM chunks_fts WHERE rowid = ?",
                    [(cid,) for cid in old_chunk_ids],
                )

            self.connection.execute(
                "DELETE FROM extractions WHERE document_id = ?",
                (document_id,),
            )

            extraction_cursor = self.connection.execute(
                """
                INSERT INTO extractions
                    (document_id, extractor_name, status, error, full_text,
                     char_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    extraction.extractor,
                    extraction.status,
                    extraction.error,
                    extraction.text,
                    extraction.char_count,
                    _utc_now(),
                ),
            )
            extraction_id = extraction_cursor.lastrowid

            for chunk in chunks:
                chunk_cursor = self.connection.execute(
                    """
                    INSERT INTO chunks
                        (extraction_id, chunk_index, text, start_offset, end_offset)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        extraction_id,
                        chunk.index,
                        chunk.text,
                        chunk.start_offset,
                        chunk.end_offset,
                    ),
                )
                chunk_id = chunk_cursor.lastrowid

                # rowid 直接复用 chunk_id，查询时靠这个字段跟 chunks 表关联，
                # 不用另外维护一张"chunk_id -> fts_rowid"的映射表。
                self.connection.execute(
                    "INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)",
                    (chunk_id, chunk.text),
                )

                vector = vector_by_chunk_index.get(chunk.index)
                if vector is not None:
                    vector_array = np.asarray(vector, dtype=np.float32)

                    if vector_array.ndim != 1 or vector_array.shape[0] != model_info.dimension:
                        raise ValueError("向量维度与模型信息不一致")

                    self.connection.execute(
                        """
                        INSERT INTO embeddings
                            (chunk_id, model_id, dimension, vector)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            model_id,
                            model_info.dimension,
                            vector_array.tobytes(),
                        ),
                    )

            self._refresh_metadata_from_content(
                document_id,
                extraction.text,
                page_count=getattr(extraction, "page_count", None),
            )

    def get_model_id(self, model_info):
        """按模型信息查找已入库的模型记录。"""

        row = self.connection.execute(
            """
            SELECT id FROM embedding_models
            WHERE model_name = ? AND dimension = ? AND normalized = ?
            """,
            (
                model_info.model_name,
                model_info.dimension,
                int(model_info.normalized),
            ),
        ).fetchone()
        if row is None:
            return None
        return row["id"]

    def iter_search_vectors(self, model_id):
        """读取指定模型生成的全部 chunk 向量和展示所需元数据。"""

        cursor = self.connection.execute(
            """
            SELECT
                d.id AS document_id,
                d.path AS path,
                c.id AS chunk_id,
                c.chunk_index AS chunk_index,
                c.text AS chunk_text,
                e.dimension AS dimension,
                e.vector AS vector
            FROM embeddings e
            JOIN chunks c ON c.id = e.chunk_id
            JOIN extractions x ON x.id = c.extraction_id
            JOIN documents d ON d.id = x.document_id
            WHERE e.model_id = ?
              AND d.is_present = 1
              AND x.status = 'success'
            """,
            (model_id,),
        )
        yield from cursor

    def search_keyword_chunks(self, query):
        """用 FTS5 关键词检索，按 bm25 分数从好到坏排序，返回命中的 chunk 及
        所属文档信息。bm25 分数越小代表匹配度越高（这是 FTS5 的既定约定，
        不是"数值越大越好"的常见直觉，真实测过验证过，见 semantic_search.py
        混合检索那部分的注释）。

        不在这里限制返回条数——同一个文档可能有好几个 chunk 命中，过早在
        chunk 级别截断，可能会把"命中了很多个 chunk、按文档聚合起来其实排名
        很靠前"的文档提前挤掉。要不要截断、截多少，交给调用方在按文档聚合、
        算出最终排序之后再做。

        FTS5 的 MATCH 查询语法里 `"`、`*`、AND/OR/NOT 这些是有特殊含义的保留
        字符/关键词，用户的自然语言查询里凑巧出现是完全可能的（比如一句话里
        真的有个双引号），这种情况下 MATCH 会抛语法错误——捕获它、返回空列表，
        让关键词检索这一路安静地不参与这次排序，不能因为这个让整个混合检索
        崩掉（向量检索那一路完全不受这个语法限制，可以正常兜底）。
        """
        try:
            cursor = self.connection.execute(
                """
                SELECT c.id AS chunk_id, d.id AS document_id, d.path AS path,
                       c.chunk_index AS chunk_index, c.text AS chunk_text,
                       bm25(chunks_fts) AS bm25_score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                JOIN extractions x ON x.id = c.extraction_id
                JOIN documents d ON d.id = x.document_id
                WHERE chunks_fts MATCH ? AND d.is_present = 1 AND x.status = 'success'
                ORDER BY bm25_score ASC
                """,
                (query,),
            )
            return cursor.fetchall()
        except sqlite3.OperationalError:
            return []

    def search_document_tags(self, query):
        """用 FTS5 在标签这一层做关键词检索，按 bm25 从好到坏排序，返回命中的
        文档。跟 search_keyword_chunks() 是同一套逻辑，唯一区别是粒度——这里
        rowid 直接就是 document_id，一份文档只有一行，天然不需要再按文档聚合
        去重（search_keyword_chunks() 因为一份文档可能有好几个 chunk 命中，
        需要调用方事后聚合；这里不存在这个问题）。同样要兜住 FTS5 MATCH 语法
        保留字符导致的解析错误，让这一路安静地不参与排序，不拖垮整个搜索。
        """
        try:
            cursor = self.connection.execute(
                """
                SELECT d.id AS document_id, d.path AS path,
                       document_tags_fts.tags_text AS tags_text,
                       bm25(document_tags_fts) AS bm25_score
                FROM document_tags_fts
                JOIN documents d ON d.id = document_tags_fts.rowid
                WHERE document_tags_fts MATCH ? AND d.is_present = 1
                ORDER BY bm25_score ASC
                """,
                (query,),
            )
            return cursor.fetchall()
        except sqlite3.OperationalError:
            return []

    def ensure_metadata_populated(self):
        """为尚未写入 document_metadata 的历史存量记录补齐元数据（幂等，返回补齐行数）。

        作用：升级代码后直接打开旧数据库跑 search / index 时，在 __init__ 阶段自动从库内现成的
        documents + extractions 表毫秒级补齐元数据，无需重新提取文本或重算向量，也不引入任何
        文档格式解析库依赖。全部补齐后，下面的查询不到 1 毫秒就会返回空列表直接退出。
        """
        rows = self.connection.execute(
            """
            SELECT d.id AS document_id, d.path AS path, d.basic_type AS basic_type,
                   d.mtime_ns AS mtime_ns, COALESCE(x.full_text, '') AS full_text
            FROM documents d
            LEFT JOIN document_metadata m ON m.document_id = d.id
            LEFT JOIN extractions x ON x.document_id = d.id
            WHERE m.document_id IS NULL
            """
        ).fetchall()
        if not rows:
            return 0

        batch = []
        for row in rows:
            path_obj = Path(row["path"])
            birthtime_sec = None
            try:
                if path_obj.exists():
                    birthtime_sec = getattr(path_obj.stat(), "st_birthtime", None)
            except OSError:
                pass

            meta = build_document_metadata(
                resolved_path=row["path"],
                basic_type=row["basic_type"],
                mtime_ns=row["mtime_ns"] or 0,
                birthtime_sec=birthtime_sec,
                full_text=row["full_text"],
            )
            batch.append((
                row["document_id"],
                meta.doc_kind,
                meta.extension,
                meta.page_count,
                meta.file_mtime,
                meta.file_ctime,
                meta.content_date,
                meta.content_date_source,
                meta.effective_date,
                meta.dir_path,
            ))

        with self.connection:
            self.connection.executemany(
                """
                INSERT OR REPLACE INTO document_metadata
                    (document_id, doc_kind, extension, page_count, file_mtime, file_ctime,
                     content_date, content_date_source, effective_date, dir_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
        return len(batch)

    def list_searchable_paths(self):
        """返回当前存在的文档和代码文件的路径及目录元数据，给"文件名/路径"这一路检索用。

        直接连表取出预先算好的 dir_path 和 volume_label，调用方（_path_search）不用再每次
        手工截断绝对路径的最后三段，既消除了目录层深限制，也不会误匹配系统用户名。
        图片和音视频暂时不参与文档检索；相机原始文件（.raf 等）被归为 unknown，这里只列
        文档和代码类型，避免上千张照片挤占候选池。
        """
        cursor = self.connection.execute(
            """
            SELECT d.id AS document_id,
                   d.path AS path,
                   d.volume_label AS volume_label,
                   COALESCE(m.dir_path, '') AS dir_path
            FROM documents d
            LEFT JOIN document_metadata m ON m.document_id = d.id
            WHERE d.is_present = 1 AND basic_type IN ('document', 'code')
            """
        )
        return cursor.fetchall()

    def filter_document_ids(
        self,
        date_from=None,
        date_to=None,
        date_type="auto",
        doc_kinds=(),
        location=None,
    ):
        """按时间区间、文件格式类别、存放位置执行结构化硬过滤，返回匹配的 document_id 集合。

        多维度之间是 AND 关系（同时满足）；doc_kinds 列表内部是 OR 关系（如"Word 或 PDF"）。
        date_type="file" 时查文件修改日期 file_mtime（对应"整理/修改/下载时间"）；
        默认 "auto" 时查 effective_date（有单据/业务日期优先按业务日期，无则按文件日期）。
        """
        clauses = ["d.is_present = 1"]
        params = []

        date_col = "m.file_mtime" if date_type == "file" else "m.effective_date"
        if date_from:
            clauses.append(f"{date_col} >= ?")
            params.append(date_from)
        if date_to:
            clauses.append(f"{date_col} <= ?")
            params.append(date_to)

        kind_subclauses = []
        for raw_kind in doc_kinds or ():
            k = str(raw_kind).strip().lower().lstrip(".")
            if not k:
                continue
            if k == "excel":
                kind_subclauses.append("m.extension IN ('.xlsx', '.xls')")
            elif k == "csv":
                kind_subclauses.append("m.extension IN ('.csv', '.tsv')")
            elif k == "json":
                kind_subclauses.append("m.extension IN ('.json', '.jsonl')")
            elif k in ("html", "htm", "web"):
                kind_subclauses.append("m.doc_kind = 'web'")
            elif k in ("ppt", "pptx", "presentation"):
                kind_subclauses.append("m.doc_kind = 'presentation'")
            elif k in ("doc", "docx", "word"):
                kind_subclauses.append("m.doc_kind = 'word'")
            elif k in ("md", "markdown"):
                kind_subclauses.append("m.doc_kind = 'markdown'")
            elif k in ("txt", "text"):
                kind_subclauses.append("m.doc_kind = 'text'")
            elif k in ("pdf", "spreadsheet", "data", "code", "project", "image", "media", "archive"):
                kind_subclauses.append("m.doc_kind = ?")
                params.append(k)
            else:
                kind_subclauses.append("m.extension = ?")
                params.append(f".{k}")

        if kind_subclauses:
            clauses.append("(" + " OR ".join(kind_subclauses) + ")")

        where_sql = " AND ".join(clauses)
        rows = self.connection.execute(
            f"""
            SELECT d.id AS document_id, d.volume_label AS volume_label, m.dir_path AS dir_path
            FROM documents d
            JOIN document_metadata m ON m.document_id = d.id
            WHERE {where_sql}
            """,
            params,
        ).fetchall()

        if not location:
            return {row["document_id"] for row in rows}

        # 位置过滤放在 Python 层做，有两个原因：
        # 1. SQLite 内置的 LOWER() 只处理 ASCII 字符，遇到带大小写混合的非 ASCII 目录名不可靠；
        # 2. 英文短目录名（如 "doc"）需要按路径段做词边界检查，否则会误命中 "Documents"。
        loc = _normalize_location_token(location)
        if not loc:
            return {row["document_id"] for row in rows}

        matched_ids = set()
        for row in rows:
            if _location_matches(loc, row["dir_path"] or "", row["volume_label"] or ""):
                matched_ids.add(row["document_id"])
        return matched_ids

    def list_documents_for_pure_filter(self, document_ids):
        """当用户查询只包含硬条件而没有额外内容主题词时（如"个人技术文档输出里的 HTML 网页"），
        直接按文档日期倒序列出满足条件的文档及其首段预览文本，避免把空泛的载体词送进精排被误杀。
        """
        if not document_ids:
            return []
        ordered_ids = sorted(document_ids)
        placeholders = ",".join("?" for _ in ordered_ids)
        rows = self.connection.execute(
            f"""
            SELECT d.id AS document_id,
                   d.path AS path,
                   COALESCE(c.chunk_index, -1) AS chunk_index,
                   COALESCE(c.text, '') AS chunk_text
            FROM documents d
            JOIN document_metadata m ON m.document_id = d.id
            LEFT JOIN extractions x ON x.document_id = d.id
            LEFT JOIN chunks c ON c.extraction_id = x.id AND c.chunk_index = 0
            WHERE d.is_present = 1
              AND d.basic_type IN ('document', 'code', 'data')
              AND d.id IN ({placeholders})
            ORDER BY m.effective_date DESC, d.mtime_ns DESC, d.path ASC
            """,
            ordered_ids,
        ).fetchall()
        return rows

    def _get_or_create_model(self, model_info):
        """取得模型记录；同一模型配置只保存一条。"""

        normalized = int(model_info.normalized)
        self.connection.execute(
            """
            INSERT OR IGNORE INTO embedding_models
                (model_name, dimension, normalized)
            VALUES (?, ?, ?)
            """,
            (model_info.model_name, model_info.dimension, normalized),
        )
        row = self.connection.execute(
            """
            SELECT id FROM embedding_models
            WHERE model_name = ? AND dimension = ? AND normalized = ?
            """,
            (model_info.model_name, model_info.dimension, normalized),
        ).fetchone()
        return row["id"]

    def clear_tagging_results(self):
        """清空旧有的打标签历史数据，保证重新打标签时无残存数据。

        当前打标签管线（tagging.py）已经不再调用这个方法了（Step 0 无条件
        清空的做法在崩溃安全性排查里被认定有风险，改成了逐文档 upsert，见
        save_tagging_result() 的注释），这里留着只是为了不留半吊子的失效
        方法——真要调用它，document_tags_fts 也要一起清，不然会留下指向已经
        不存在的 document_tags 关联的孤儿索引行。
        """
        with self.connection:
            self.connection.execute("DELETE FROM document_tags;")
            self.connection.execute("DELETE FROM document_tags_fts;")
            self.connection.execute("DELETE FROM tagging_results;")
            self.connection.execute("DELETE FROM tags;")

    def save_tagging_result(
        self,
        document_id,
        tags=(),
        confidence=0.9,
        status="tagged",
        reasoning="",
    ):
        """保存或更新文档的打标签结果（reasoning + 标签关联），不再关联分类。"""

        now_str = _utc_now()

        # 防坑点 1：使用 with self.connection 开启 SQLite 原子事务！
        # 保证的是"这一个文档的打标签结果 + 标签关联"这一组写入要么全部成功、
        # 要么全部不生效，不会出现"存了 tagging_results 但标签关联没写全"这种
        # 半吊子状态。注意这个保证只到"单个文档"这个粒度——之前这里的注释错误
        # 地暗示了"整个批量打标签过程"的原子性，实测验证过那个说法不成立：
        # sqlite3 的 `with conn:` 不支持真正的嵌套事务，如果调用方（比如批量
        # 循环）在外面又包了一层 `with index.connection:`，内层这个 with 退出时
        # 会提前把已经处理过的部分真正提交到磁盘，不会等到外层一起处理完才
        # commit/rollback。所以调用这个方法的地方不应该再在外面包一层
        # `with index.connection:` 期待"批量全部提交或全部回滚"，见
        # tagging.py 里 Step 5 持久化那段的注释。
        with self.connection:
            # 防坑点 2：使用 ON CONFLICT DO UPDATE (Upsert) 而非 INSERT OR REPLACE。
            # INSERT OR REPLACE 的底层物理动作是先物理删除旧行再插入新行（会导致自增 ID 发生变动/抖动，破坏外键引用）。
            # ON CONFLICT DO UPDATE 可以在保留原始主键 id 不变的前提下，在原位置做原地覆盖更新。
            self.connection.execute(
                """
                INSERT INTO tagging_results
                    (document_id, confidence, status, reasoning, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    confidence = excluded.confidence,
                    status = excluded.status,
                    reasoning = excluded.reasoning,
                    created_at = excluded.created_at
                """,
                (document_id, confidence, status, reasoning, now_str),
            )

            # 防坑点 3：多对多标签列表的“先删后加”策略。
            # N:M 关联若直接 UPDATE，无法移除旧有但本次未传入的废弃标签（产生鬼魂数据）。
            # 必须先显式清空该文档的所有旧关联标签，再重新批量绑定最新算出的标签。
            self.connection.execute(
                "DELETE FROM document_tags WHERE document_id = ?",
                (document_id,),
            )

            # 批量绑定新的标签关联，顺便攒一份干净的标签名列表给下面的
            # document_tags_fts 用——不能直接复用 tags 参数，它里面可能混着
            # (name, confidence) 元组、空字符串这些需要过滤/取出名字的情况。
            clean_tag_names = []
            for item in tags:
                if isinstance(item, tuple):
                    tag_name, tag_conf = item[0], float(item[1])
                else:
                    tag_name, tag_conf = str(item), float(confidence)

                tag_name = tag_name.strip()
                if not tag_name:
                    continue
                clean_tag_names.append(tag_name)
                tag_id = self._get_or_create_tag(tag_name)
                self.connection.execute(
                    """
                    INSERT INTO document_tags (document_id, tag_id, confidence)
                    VALUES (?, ?, ?)
                    ON CONFLICT(document_id, tag_id) DO UPDATE SET
                        confidence = excluded.confidence
                    """,
                    (document_id, tag_id, tag_conf),
                )

            # document_tags_fts 的 rowid 复用 document_id，跟 chunks_fts 复用
            # chunk_id 是同一个思路。FTS5 虚拟表没有 ON CONFLICT 语法，重新
            # 打标签要先删掉这份文档的旧索引行再插入新的，不能直接覆盖写。
            self.connection.execute(
                "DELETE FROM document_tags_fts WHERE rowid = ?",
                (document_id,),
            )
            if clean_tag_names:
                self.connection.execute(
                    "INSERT INTO document_tags_fts(rowid, tags_text) VALUES (?, ?)",
                    (document_id, " ".join(clean_tag_names)),
                )

    def iter_tagging_results(self, document_ids=None):
        """读取文档的打标签状态、置信度、reasoning 及标签列表。

        document_ids：可选，传入的话只返回这几个 document_id（给 main.py 的
        `tags --tag` 筛选功能用——先用 search_document_tags() 按标签关键词
        找出命中的文档 id，再传进来只取这几份的完整详情，不重新发明一套
        查询逻辑，只是加一层可选的范围限制）。传 None（默认）返回全部，
        传空列表直接不产出任何结果（不值得为了返回"什么都没有"跑一次
        全表查询）。
        """
        where_clause = "WHERE d.is_present = 1"
        params = ()
        if document_ids is not None:
            if not document_ids:
                return
            placeholders = ",".join("?" for _ in document_ids)
            where_clause += f" AND d.id IN ({placeholders})"
            params = tuple(document_ids)

        cursor = self.connection.execute(
            f"""
            SELECT
                d.id AS document_id,
                d.path AS path,
                d.basic_type AS basic_type,
                dc.confidence AS confidence,
                dc.status AS status,
                dc.reasoning AS reasoning,
                dc.created_at AS created_at
            FROM documents d
            JOIN tagging_results dc ON dc.document_id = d.id
            {where_clause}
            ORDER BY dc.created_at DESC
            """,
            params,
        )

        for row in cursor.fetchall():
            doc_id = row["document_id"]
            # 查出该文档绑定的所有标签名称
            tag_rows = self.connection.execute(
                """
                SELECT t.name
                FROM document_tags dt
                JOIN tags t ON t.id = dt.tag_id
                WHERE dt.document_id = ?
                ORDER BY t.name ASC
                """,
                (doc_id,),
            ).fetchall()

            tags_list = [tr["name"] for tr in tag_rows]

            yield {
                "document_id": doc_id,
                "path": row["path"],
                "basic_type": row["basic_type"],
                "confidence": row["confidence"],
                "status": row["status"],
                "reasoning": row["reasoning"],
                "tags": tags_list,
                "created_at": row["created_at"],
            }

    def _get_or_create_tag(self, tag_name):
        """获取或创建标签字典记录，返回 tag_id。"""

        tag_name = tag_name.strip()
        now_str = _utc_now()
        self.connection.execute(
            """
            INSERT OR IGNORE INTO tags (name, created_at)
            VALUES (?, ?)
            """,
            (tag_name, now_str),
        )
        row = self.connection.execute(
            "SELECT id FROM tags WHERE name = ?",
            (tag_name,),
        ).fetchone()
        return row["id"]


