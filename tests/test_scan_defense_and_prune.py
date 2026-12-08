"""测试阶段 1 本地扫描防御（内置垃圾过滤、全局 ignore 规则、超大机器产物跳过）、
prune 物理瘦身，以及 tagging.py 的完整句校验修复。
"""

import json
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steward import scan
from steward.document_index import DocumentIndex
from steward.indexing import build_index
from steward.tagging import (
    SKIPPED_SHORT_REASONING,
    _reasoning_looks_complete,
    run_tagging_pipeline,
)


@dataclass
class _DummyModelInfo:
    model_name: str = "dummy-bge"
    dimension: int = 4
    normalized: bool = True


class _DummyEmbedder:
    info = _DummyModelInfo()

    def embed_documents(self, texts):
        return np.ones((len(texts), 4), dtype=np.float32) * 0.5


class ScanDefenseTests(unittest.TestCase):
    def test_builtin_ignores_bundles_caches_logs_and_lockfiles(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ignore_file = root / "ignore.txt"

            # 应保留的正常用户文件
            (root / "notes").mkdir()
            good_md = root / "notes" / "架构笔记.md"
            good_md.write_text("# 架构笔记\n正文内容", encoding="utf-8")

            # 应被内置规则跳过的 macOS Bundle、日志/缓存目录、锁文件与压缩产物
            (root / "Demo.app" / "Contents").mkdir(parents=True)
            (root / "Demo.app" / "Contents" / "Info.plist").write_text("plist", encoding="utf-8")

            (root / "Photos.photoslibrary" / "database").mkdir(parents=True)
            (root / "Photos.photoslibrary" / "database" / "meta.json").write_text("{}", encoding="utf-8")

            (root / "session-1" / "logs").mkdir(parents=True)
            (root / "session-1" / "logs" / "main.log").write_text("log line", encoding="utf-8")

            (root / "__MACOSX").mkdir()
            (root / "__MACOSX" / "._foo.pdf").write_text("junk", encoding="utf-8")

            (root / "notes" / "package-lock.json").write_text("{}", encoding="utf-8")
            (root / "notes" / "vendor.min.js").write_text("var a=1;", encoding="utf-8")
            (root / "notes" / "app.js.map").write_text("{}", encoding="utf-8")

            found = [p.resolve() for p in scan.iter_files(root, ignore_file=ignore_file)]
            self.assertEqual(found, [good_md.resolve()])

    def test_global_ignore_add_list_remove_and_local_stewardignore(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "docs"
            root.mkdir()
            ignore_file = Path(tmpdir) / "ignore.txt"

            codex_dir = root / "Codex"
            codex_dir.mkdir()
            (codex_dir / "work.json").write_text("{}", encoding="utf-8")

            export_dir = root / "session-export-12345"
            export_dir.mkdir()
            (export_dir / "dump.txt").write_text("dump", encoding="utf-8")

            keep_file = root / "keep.md"
            keep_file.write_text("保留文档", encoding="utf-8")
            manifest_file = root / "foo-manifest.json"
            manifest_file.write_text("{}", encoding="utf-8")

            # 测试全局 ignore CRUD
            norm1, added1 = scan.add_ignore_entry(str(codex_dir), ignore_file=ignore_file)
            _, added_dup = scan.add_ignore_entry(str(codex_dir), ignore_file=ignore_file)
            scan.add_ignore_entry("session-export-*", ignore_file=ignore_file)
            self.assertTrue(added1)
            self.assertFalse(added_dup)
            self.assertEqual(scan.list_ignore_entries(ignore_file), [norm1, "session-export-*"])

            # 叠加目录根 .stewardignore
            (root / ".stewardignore").write_text("*-manifest.json\n", encoding="utf-8")

            found = [p.resolve() for p in scan.iter_files(root, ignore_file=ignore_file)]
            self.assertEqual(found, [keep_file.resolve()])

            # 移除规则后，Codex/ 恢复可见
            removed_cnt = scan.remove_ignore_entry(str(codex_dir), ignore_file=ignore_file)
            self.assertEqual(removed_cnt, 1)
            found_after = [p.resolve() for p in scan.iter_files(root, ignore_file=ignore_file)]
            self.assertIn((codex_dir / "work.json").resolve(), found_after)


class OversizedDefenseAndPruneTests(unittest.TestCase):
    def test_oversized_code_and_manifest_skip_chunking_but_keep_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "downloads"
            root.mkdir()
            db_path = Path(tmpdir) / "test.db"
            ignore_file = Path(tmpdir) / "ignore.txt"

            # 1. >1MB 零散 .js 打包产物：应登记元数据但跳过切块与向量
            big_js = root / "packed_bundle.js"
            big_js.write_text("var x = 'abcdefg';\n" * 65_000, encoding="utf-8")

            # 2. >2MB 机器清单 JSON：应登记元数据但跳过切块与向量
            big_manifest = root / "source-manifest.json"
            big_manifest.write_text('{"data": "' + ("a" * 2_200_000) + '"}', encoding="utf-8")

            # 3. 正常文档：正常提取与切块
            normal_md = root / "设计方案.md"
            normal_md.write_text("# 端侧索引防御\n正常文档必须完整建索引。", encoding="utf-8")

            stats = build_index(root, _DummyEmbedder(), db_path=db_path, ignore_file=ignore_file)
            self.assertEqual(stats["skipped_oversized_files"], 2)
            self.assertEqual(stats["indexed_files"], 1)

            with DocumentIndex(db_path) as index:
                doc_count = index.connection.execute("SELECT COUNT(*) FROM documents WHERE is_present=1").fetchone()[0]
                ext_count = index.connection.execute("SELECT COUNT(*) FROM extractions").fetchone()[0]
                self.assertEqual(doc_count, 3)
                self.assertEqual(ext_count, 1)

    def test_ignore_reindex_and_prune_removes_fts_and_reclaims_space(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "docs"
            (root / "Codex").mkdir(parents=True)
            (root / "Notes").mkdir(parents=True)
            db_path = Path(tmpdir) / "test.db"
            ignore_file = Path(tmpdir) / "ignore.txt"

            junk_doc = root / "Codex" / "scratch.md"
            junk_doc.write_text("客户端临时草稿 独特关键词_CODEX999", encoding="utf-8")
            good_doc = root / "Notes" / "guide.md"
            good_doc.write_text("个人正式笔记 独特关键词_KEEP888", encoding="utf-8")

            # 第 1 轮：未忽略，两份均入库
            build_index(root, _DummyEmbedder(), db_path=db_path, ignore_file=ignore_file)
            with DocumentIndex(db_path) as index:
                self.assertEqual(len(index.search_keyword_chunks('"独特关键词_CODEX999"')), 1)
                self.assertEqual(len(index.search_keyword_chunks('"独特关键词_KEEP888"')), 1)

            # 加入忽略规则并再跑一次增量 index -> Codex/ 自动标记 is_present=0
            scan.add_ignore_entry("Codex/", ignore_file=ignore_file)
            stats2 = build_index(root, _DummyEmbedder(), db_path=db_path, ignore_file=ignore_file)
            self.assertEqual(stats2["removed_files"], 1)

            with DocumentIndex(db_path) as index:
                preview = index.prune_absent_documents(dry_run=True)
                self.assertEqual(preview["removed_documents"], 1)
                self.assertEqual(preview["removed_chunks"], 1)

                pruned = index.prune_absent_documents(dry_run=False)
                self.assertEqual(pruned["removed_documents"], 1)
                self.assertEqual(pruned["removed_chunks"], 1)

                # 物理删除后：Codex 记录在主表与 FTS5 均彻底消失，正式笔记完好无损
                self.assertEqual(index.connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 1)
                self.assertEqual(index.connection.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0], 1)
                self.assertEqual(len(index.search_keyword_chunks('"独特关键词_CODEX999"')), 0)
                self.assertEqual(len(index.search_keyword_chunks('"独特关键词_KEEP888"')), 1)


class TaggingCompletenessTests(unittest.TestCase):
    def test_complete_sentences_without_period_pass_and_truncations_fail(self):
        # 之前被误杀的真实完整陈述句（仅漏末尾句号）
        self.assertTrue(
            _reasoning_looks_complete(
                "本文档详细阐述了在 Nest.js 项目中实现大文件分片上传的技术方案与代码实现步骤"
            )
        )
        self.assertTrue(
            _reasoning_looks_complete(
                "该文件是周凯文向深圳市不动产登记中心提交的不动产信息查询申请结果告知单，显示未查到任何不动产信息"
            )
        )
        # 真正生成中途断掉的残句依然被拦截
        self.assertFalse(_reasoning_looks_complete("文件标题明确提及"))
        self.assertFalse(_reasoning_looks_complete("该文件主要包含："))
        self.assertFalse(_reasoning_looks_complete("详细介绍了（前端工程化"))
        self.assertFalse(_reasoning_looks_complete("短句"))

    def test_retry_failed_only_retries_slm_failures_not_short_or_tagged(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "docs"
            root.mkdir()
            db_path = Path(tmpdir) / "test.db"
            ignore_file = Path(tmpdir) / "ignore.txt"

            ok_doc = root / "ok.md"
            ok_doc.write_text("这是一份已经成功打完标签的正式技术文档，内容长度远超三十个字符。", encoding="utf-8")
            short_doc = root / "short.md"
            short_doc.write_text("太短了", encoding="utf-8")
            failed_doc = root / "failed.md"
            failed_doc.write_text("这是一份之前因为截断校验误杀而解析失败的正式合同文档，长度足够长。", encoding="utf-8")

            embedder = _DummyEmbedder()
            build_index(root, embedder, db_path=db_path, ignore_file=ignore_file)

            with DocumentIndex(db_path) as index:
                rows = {
                    Path(r["path"]).name: r["id"]
                    for r in index.connection.execute("SELECT id, path FROM documents").fetchall()
                }
                index.save_tagging_result(
                    document_id=rows["ok.md"],
                    tags=[("技术文档", 0.9)],
                    confidence=0.9,
                    status="tagged",
                    reasoning="已打标签文档",
                )
                index.save_tagging_result(
                    document_id=rows["short.md"],
                    tags=[],
                    confidence=0.0,
                    status="untagged",
                    reasoning=SKIPPED_SHORT_REASONING,
                )
                index.save_tagging_result(
                    document_id=rows["failed.md"],
                    tags=[],
                    confidence=0.0,
                    status="untagged",
                    reasoning="SLM 输出 JSON 解析失败",
                )

                called_paths = []

                def fake_tag_doc(client, model, path, text):
                    called_paths.append(Path(path).name)
                    return {"reasoning": "这是一份正式合同文档，用于测试重试机制", "tags": ["合同", "重试测试"]}

                with (
                    mock.patch("steward.tagging._build_llm_client", return_value=object()),
                    mock.patch("steward.tagging._tag_document", side_effect=fake_tag_doc),
                ):
                    # 1. 默认增量模式：三份都不应再被调用（不触碰已打完/短文本/历史失败）
                    stats_default = run_tagging_pipeline(index, embedder=embedder, force=False, retry_failed=False)
                    self.assertEqual(stats_default["total_documents"], 0)
                    self.assertEqual(called_paths, [])

                    # 2. --retry-failed 模式：只精准重试 failed.md，不碰 ok.md 也不碰 short.md
                    stats_retry = run_tagging_pipeline(index, embedder=embedder, force=False, retry_failed=True)
                    self.assertEqual(stats_retry["total_documents"], 1)
                    self.assertEqual(stats_retry["tagged_count"], 1)
                    self.assertEqual(called_paths, ["failed.md"])

                    status_map = {
                        Path(r["path"]).name: r["status"]
                        for r in index.connection.execute(
                            "SELECT d.path, tr.status FROM documents d JOIN tagging_results tr ON tr.document_id = d.id"
                        ).fetchall()
                    }
                    self.assertEqual(status_map["ok.md"], "tagged")
                    self.assertEqual(status_map["short.md"], "untagged")
                    self.assertEqual(status_map["failed.md"], "tagged")

                    # 3. 再次跑 --retry-failed：已全部修复，0 份待处理
                    called_paths.clear()
                    stats_again = run_tagging_pipeline(index, embedder=embedder, force=False, retry_failed=True)
                    self.assertEqual(stats_again["total_documents"], 0)
                    self.assertEqual(called_paths, [])


if __name__ == "__main__":
    unittest.main()
