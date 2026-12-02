"""通用文档结构化元数据提取与 SQLite 多条件过滤单元测试。"""

import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from steward.chunking import TextChunk
from steward.document_index import DocumentIndex
from steward.embeddings import EmbeddingModelInfo
from steward.extractors import ExtractionResult
from steward.metadata import (
    classify_doc_kind,
    derive_dir_path,
    extract_content_date,
    searchable_folder_text,
)


class ContentDateExtractionTest(unittest.TestCase):
    def test_frontmatter_date_takes_priority(self):
        md = "---\ntitle: 架构复盘\ndate: 2025-03-18\n---\n正文中提到 2020-01-01 的历史事件。"
        self.assertEqual(extract_content_date("notes/review.md", md), ("2025-03-18", "frontmatter"))

    def test_labeled_business_dates_across_document_types(self):
        # 电子发票（栏目名与日期之间夹着税务局单元格）
        invoice_text = "电子发票（普通发票）\n开票日期：\n深圳市税务局\n2025年07月03日\n价税合计 128.00"
        self.assertEqual(
            extract_content_date("dzfp_20250704180219.pdf", invoice_text),
            ("2025-07-03", "labeled_date"),
        )
        # 劳动/租房合同
        contract_text = "甲方：某公司  乙方：张三\n本合同签订日期：2024-06-15"
        self.assertEqual(extract_content_date("房屋租赁合同.pdf", contract_text), ("2024-06-15", "labeled_date"))
        # 体检报告
        report_text = "健康体检报告\n体检日期: 2025/09/08\n各项指标正常"
        self.assertEqual(extract_content_date("report.pdf", report_text), ("2025-09-08", "labeled_date"))
        # 英文账单/收据与合同（美式 Month DD, YYYY 与英式 DD Month YYYY）
        en_invoice = "Stripe Receipt\nInvoice Date: October 15, 2025\nAmount Paid: $20.00"
        self.assertEqual(extract_content_date("receipt.pdf", en_invoice), ("2025-10-15", "labeled_date"))
        en_letter = "Issue Date: 3rd Jul. 2024\nSubject: Offer Letter"
        self.assertEqual(extract_content_date("offer.pdf", en_letter), ("2024-07-03", "labeled_date"))

    def test_short_single_date_invoice_with_distant_column_layout(self):
        # 模拟 PDF 分栏使"开票日期："和唯一日期相隔超过 80 字符
        filler = "购买方名称：某某电子有限公司 统一社会信用代码：91440300MA5XXXXXXX " * 3
        text = f"电子发票\n开票日期：\n{filler}\n2026年03月29日"
        self.assertEqual(extract_content_date("餐饮1.pdf", text), ("2026-03-29", "labeled_date"))

    def test_negative_dates_and_templates_are_rejected(self):
        # 身份证：只有出生日期和有效期限，不应误提为文档日期
        id_card_text = "姓名 张三\n出生 1993年8月7日\n公民身份号码 **************1234\n有效期限 2022.10.17-2042.10.17"
        self.assertEqual(extract_content_date("身份证正反面.pdf", id_card_text), (None, None))

        # 跨行不同日期栏目：签发日期是 DD/MM/YYYY 未命中时，绝不能跨过"预定在日逗留日期"去抓后面的日期
        form_text = "签发日期15/08/2020\n有效日期14/08/2030\n预定在日逗留日期2024/08/01"
        self.assertEqual(extract_content_date("申请表.pdf", form_text), (None, None))

        # 空白/填写模板文件：里面的日期是填表举例，不算真实业务日期
        template_text = "申请日期：2024-08-01"
        self.assertEqual(extract_content_date("赴日申请表填写模板.pdf", template_text), (None, None))

        # 英文证件/账单上的出生日期、到期日、有效期同样排除
        en_id = "Passport\nDate of Birth: Jan 5, 1993\nExpiration Date: Dec 31, 2030\nDue Date: Nov 20, 2025"
        self.assertEqual(extract_content_date("passport.pdf", en_id), (None, None))

    def test_filename_date_fallback(self):
        self.assertEqual(extract_content_date("20250609 周资料.pdf", "无日期正文"), ("2025-06-09", "filename"))
        self.assertEqual(extract_content_date("2024-11-15_会议纪要.md", "讨论内容"), ("2024-11-15", "filename"))
        # 普通数字（如 2048 小游戏、非法月日）不误判
        self.assertEqual(extract_content_date("20489999_demo.js", ""), (None, None))


class PathAndKindMetadataTest(unittest.TestCase):
    def test_dir_path_and_searchable_folder_text(self):
        p1 = Path.home() / "Documents" / "报销相关" / "2025一季度发票" / "餐饮1.pdf"
        dir1 = derive_dir_path(p1)
        self.assertEqual(dir1, "Documents/报销相关/2025一季度发票")
        # 粗筛路径打分应剥掉顶层通用容器 Documents，保留深层业务目录
        self.assertEqual(searchable_folder_text(dir1, "本机"), "报销相关/2025一季度发票")

        # 直接放在 ~/Downloads 根下的文件，保留 downloads
        p2 = Path.home() / "Downloads" / "setup.pdf"
        dir2 = derive_dir_path(p2)
        self.assertEqual(dir2, "Downloads")
        self.assertEqual(searchable_folder_text(dir2, "本机"), "downloads")

        # 外置卷文件拼上卷名
        p3 = Path("/Volumes/LexarSSD/归档/合同.pdf")
        dir3 = derive_dir_path(p3)
        self.assertEqual(dir3, "归档")
        self.assertEqual(searchable_folder_text(dir3, "LexarSSD"), "lexarssd/归档")

    def test_classify_doc_kind(self):
        self.assertEqual(classify_doc_kind("a.xlsx", "document"), "spreadsheet")
        self.assertEqual(classify_doc_kind("b.docx", "document"), "word")
        self.assertEqual(classify_doc_kind("c.pptx", "document"), "presentation")
        self.assertEqual(classify_doc_kind("repo", "project"), "project")


class DocumentIndexFilterTest(unittest.TestCase):
    def test_metadata_persistence_backfill_and_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "test.db"

            inv_dir = root / "Documents" / "报销相关" / "2026二季度发票"
            pte_dir = root / "Documents" / "doc" / "PTE"
            dl_dir = root / "Downloads"
            inv_dir.mkdir(parents=True)
            pte_dir.mkdir(parents=True)
            dl_dir.mkdir(parents=True)

            f_inv = inv_dir / "餐饮1.pdf"
            f_xlsx = inv_dir / "经费申请.xlsx"
            f_pte = pte_dir / "20250609 周资料.pdf"
            f_dl = dl_dir / "notes.docx"
            for f in (f_inv, f_xlsx, f_pte, f_dl):
                f.write_text("dummy", encoding="utf-8")

            # 设定文件修改时间：餐饮1虽然是2026-04整理的，但正文开票日是2026-03-29；
            # 周资料文件名是2025-06-09，但假设文件在2024-08-19修改保存过
            ts_2026_04 = datetime(2026, 4, 15, 12, 0).timestamp()
            ts_2024_08 = datetime(2024, 8, 19, 12, 0).timestamp()
            os.utime(f_inv, (ts_2026_04, ts_2026_04))
            os.utime(f_xlsx, (ts_2026_04, ts_2026_04))
            os.utime(f_pte, (ts_2024_08, ts_2024_08))
            os.utime(f_dl, (ts_2024_08, ts_2024_08))

            model = EmbeddingModelInfo(model_name="dummy", dimension=4, normalized=True)
            vec = [[0.5, 0.5, 0.5, 0.5]]

            with DocumentIndex(db_path) as index:
                id_inv = index.upsert_document(f_inv, "document")
                index.save_document_content(
                    id_inv,
                    ExtractionResult(path=str(f_inv), status="success", text="开票日期：2026年03月29日", extractor="pymupdf", page_count=1),
                    [TextChunk(index=0, text="开票日期：2026年03月29日", start_offset=0, end_offset=10)],
                    vec,
                    model,
                )
                id_xlsx = index.upsert_document(f_xlsx, "document")
                id_pte = index.upsert_document(f_pte, "document")
                id_dl = index.upsert_document(f_dl, "document")

                # 1. 默认 auto 时间：发票按开票日 2026-03 命中，不会误算到 2026-04
                self.assertEqual(
                    index.filter_document_ids(date_from="2026-03-01", date_to="2026-03-31"),
                    {id_inv},
                )
                # 2. date_type="file"（按整理/修改时间）：PTE 周资料虽然文件名带 20250609，但按文件时间查 2024-08 能命中
                self.assertEqual(
                    index.filter_document_ids(date_from="2024-08-01", date_to="2024-08-31", date_type="file"),
                    {id_pte, id_dl},
                )
                # 3. 格式过滤：excel 只命中 .xlsx
                self.assertEqual(index.filter_document_ids(doc_kinds=["excel"]), {id_xlsx})
                self.assertEqual(index.filter_document_ids(doc_kinds=["word"]), {id_dl})

                # 4. 位置过滤：支持"报销相关文件夹"清洗、支持中文别名"下载" -> Downloads、且 "doc" 不误伤 "Documents"
                self.assertEqual(index.filter_document_ids(location="报销相关文件夹"), {id_inv, id_xlsx})
                self.assertEqual(index.filter_document_ids(location="下载"), {id_dl})
                self.assertEqual(index.filter_document_ids(location="doc"), {id_pte})

                # 5. 测试旧库缺失 document_metadata 时的自动回填能力
                index.connection.execute("DELETE FROM document_metadata")
                index.connection.commit()
                backfilled = index.ensure_metadata_populated()
                self.assertEqual(backfilled, 4)
                self.assertEqual(
                    index.filter_document_ids(date_from="2026-03-01", date_to="2026-03-31"),
                    {id_inv},
                )


if __name__ == "__main__":
    unittest.main()
