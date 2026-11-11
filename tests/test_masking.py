"""steward.masking 的测试：身份证号、手机号入库前遮挡。号码都是现编的。"""

import unittest

from steward.masking import _ID_CHECK_CODES, _ID_WEIGHTS, mask_sensitive_numbers


def _make_id(first17):
    """按校验码规则补上第 18 位，生成一个"格式正确"的假身份证号。"""

    total = sum(int(d) * w for d, w in zip(first17, _ID_WEIGHTS))
    return first17 + _ID_CHECK_CODES[total % 11]


class MaskingTest(unittest.TestCase):
    def test_valid_id_card_keeps_last_four(self):
        number = _make_id("11010519900101123")
        masked = mask_sensitive_numbers(f"公民身份号码 {number}")
        self.assertNotIn(number, masked)
        self.assertIn("*" * 14 + number[-4:], masked)

    def test_wrong_check_code_is_left_alone(self):
        number = _make_id("11010519900101123")
        wrong = number[:17] + ("0" if number[17] != "0" else "1")
        self.assertEqual(mask_sensitive_numbers(wrong), wrong)

    def test_longer_number_is_not_cut(self):
        # 20 位的发票号码里截出 18 位碰巧校验通过，也不能被遮
        invoice_no = _make_id("11010519900101123") + "00"
        self.assertEqual(mask_sensitive_numbers(f"发票号码：{invoice_no}"), f"发票号码：{invoice_no}")

    def test_phone_numbers(self):
        self.assertEqual(mask_sensitive_numbers("电话 13812345678"), "电话 138****5678")
        self.assertEqual(mask_sensitive_numbers("电话 138-1234-5678"), "电话 138****5678")
        self.assertEqual(mask_sensitive_numbers("电话 138 1234 5678"), "电话 138****5678")

    def test_other_numbers_untouched(self):
        text = "金额 12345678901.00 订单 213812345678 日期 20250207"
        self.assertEqual(mask_sensitive_numbers(text), text)


if __name__ == "__main__":
    unittest.main()
