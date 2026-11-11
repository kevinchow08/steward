"""写进数据库之前，把文字里的身份证号、手机号遮住一部分。

为什么在这一步做：
- 提取出来的文字会写进 extractions.full_text、chunks 和关键词索引，
  打标签时还会原样发给本地模型。只要在入库前遮住，后面所有环节拿到的
  都是遮过的版本，不用每个地方各自处理。
- OCR 让扫描件（身份证、户口本、签证材料）第一次有了文字，这类号码
  从此会大量出现，所以跟 OCR 接入一起做。

遮挡方式：保留末尾 4 位（手机号再保留前 3 位）。这跟银行、快递单的显示习惯
一致：用户还能凭"尾号 1234"认出是哪个号码，但完整号码不会留在库里。

目前只处理这两类。银行卡号、护照号格式更杂，误伤风险大，先不做。
"""

import re


# 身份证号：17 位数字 + 1 位校验码（数字或 X）。
# 前后不能紧挨着别的字母数字，不然会从更长的编号里截出 18 位来误判
# （比如电子发票的发票号码是 20 位）。
_ID_CARD_PATTERN = re.compile(r"(?<![0-9A-Za-z])(\d{17}[\dXx])(?![0-9A-Za-z])")

# 校验码的算法来自国家标准 GB 11643：前 17 位分别乘以固定权重求和，
# 对 11 取余，余数查表得到第 18 位。用它过滤掉"碰巧是 18 位的普通数字"。
_ID_WEIGHTS = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
_ID_CHECK_CODES = "10X98765432"

# 手机号：1 开头，第二位 3-9，共 11 位。允许中间用空格或横线分成 3-4-4，
# OCR 和手填表格里经常这样写。前后同样不能紧挨数字。
_PHONE_PATTERN = re.compile(r"(?<!\d)(1[3-9]\d)[- ]?(\d{4})[- ]?(\d{4})(?!\d)")


def _is_valid_id_card(number):
    """按校验码判断这 18 位是不是一个真实格式的身份证号。"""

    total = sum(int(digit) * weight for digit, weight in zip(number[:17], _ID_WEIGHTS))
    return _ID_CHECK_CODES[total % 11] == number[17].upper()


def _mask_id_card(match):
    number = match.group(1)
    if not _is_valid_id_card(number):
        return number  # 校验不通过，大概率只是普通编号，原样保留
    return "*" * 14 + number[-4:]


def _mask_phone(match):
    head, _middle, tail = match.groups()
    return f"{head}****{tail}"


def mask_sensitive_numbers(text):
    """返回遮挡过身份证号和手机号的文字。没有命中时原样返回。"""

    if not text:
        return text
    # 先处理身份证号：它是 18 位，里面可能包含一段像手机号的 11 位数字，
    # 先遮掉就不会被手机号规则拆开处理。
    text = _ID_CARD_PATTERN.sub(_mask_id_card, text)
    return _PHONE_PATTERN.sub(_mask_phone, text)
