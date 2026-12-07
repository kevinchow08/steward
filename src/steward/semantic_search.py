"""基于本地 SQLite 索引执行语义搜索——向量+关键词+文件名/路径+标签四路粗筛，
再用 cross-encoder 重排序做最终精排（先粗筛后精排，标准的两阶段 RAG 检索
设计，见 reranker.py 的说明）。"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from steward.document_index import DEFAULT_DB_PATH, DocumentIndex
from steward.metadata import searchable_folder_text
from steward.query_parser import ParsedQuery, parse_search_query


@dataclass
class SearchResult:
    """一次搜索命中的文件和对应的最佳文本片段。"""

    path: str
    score: float
    chunk_index: int
    # 完整的 chunk 正文，重排序模型靠它判断相关性。标签命中没有正文，这里放标签原文。
    # 展示时再用 compact_text() 压成一行摘要，不要存压缩后的文本：摘要太短，
    # 重排序模型只看摘要时经常判断不出相关性。
    text: str
    # 被确定性折叠到当前主结果名下的同源/重复文件路径（例如同目录同名的 .md + .pdf 双胞胎，
    # 或命中同一段完全相同正文的重复副本）。只在展示层提示，不额外占用前 top_k 的独立坑位。
    folded_paths: list = field(default_factory=list)


# Reciprocal Rank Fusion 用到的经验常数，是这个算法在信息检索领域惯用的固定值，
# 不是需要针对我们语料去调的参数——RRF 的设计目的就是不依赖调参也能给出合理的
# 融合结果，见 _rrf_merge() 的说明。
_RRF_K = 60

# RRF 融合排序之后，取排名前多少个候选交给重排序模型做精排——重排序模型
# 没法像向量检索那样提前把全部语料算好、查询来了只需要比对，每个候选都要
# 现跑一次模型推理（实测 bge-reranker-v2-m3 在这台机器上大概 100~120 毫秒
# 一对），对全部 9400 个 chunk 逐一打分要 15~38 分钟，扛不住，必须先用便宜
# 的向量+关键词+标签检索粗筛出一小批候选，只对这一小批做精细判断。
#
# 这一步的原则是"宁可多捞、不要漏掉"（检索阶段负责召回率，精确度交给重排序
# 阶段负责，这是检索增强生成领域的标准分工）——RRF 融合排序本身已经不再
# 对稠密检索的原始相似度做任何硬性门槛过滤（之前版本在这里卡了一个
# _MIN_DENSE_SCORE=0.5，撞到过真实反例："银行流水"这个查询里，真正相关的
# 发票原始相似度只有 0.4746，会被 0.5 的门槛误伤掉，而一份完全不相关的
# SQL migration 教程原始相似度有 0.545，反而能通过门槛——说明向量相似度
# 这个信号本身就不够可靠，硬卡阈值卡的位置很容易卡错，不如把"够不够相关"
# 这个判断完全交给下面更准的重排序模型，检索阶段只管把候选面撒宽一点）。
#
# 30 是用评测集实测选的：重排序改成看完整 chunk 之后，打完 80 个候选要 8.4 秒，
# 耗时基本跟候选数量成正比。调参集上候选从 80 降到 30，各项指标基本不变，
# 降到 20 才开始变差（数据见 docs/retrieval_optimization_log.md）。
# 可以用 --candidates 参数调。
DEFAULT_CANDIDATE_POOL_SIZE = 30

# 重排序模型给出的最低相关度门槛——原始分数（不是 0~1 的概率，见
# reranker.py 里 LocalReranker.score() 为什么不用 sigmoid 的说明）低于这个
# 值的候选，不算"真正相关"，直接过滤掉。
#
# 真正相关的案例分数在 -2.6~+0.5 之间（"投资建议"-1.384、"工程师思维"
# -2.637、"不动产登记"+0.534——分数越高越相关，+0.534 是最贴切的一次，
# 不动产查询单本身就是查询词的完美对应）。
#
# 第一版按"完全不相关"的极端案例（"银行流水"对应的 SQL migration 教程
# -10.945、"露营装备推荐"对应的一份不相关发票 -10.984）定过 -5.0，实测
# 直接暴露了真实回归：接入候选池上限之后重新测"露营装备推荐"（语料里
# 确实没有这个话题），冒出了 19 个分数在 -3.4~-3.55 之间、明显不相关的
# 结果（一个 App 版本号 JSON、一份 Nest 教程、一段 base64 编码）——说明
# "完全不相关"不是只会落在 -11 这种极端值附近，也会落在 -3~-4 这个更
# "暧昧"的中间地带，只用两个最极端的反例校准，覆盖不到这个区间。改成
# -2.5（卡在已知最差的真正相关案例 -2.637 附近，留一点点余量）之后重测：
# "露营装备推荐"正确清零，之前验证过的"报销发票"（62 个通过，top 3 全对）/
# "工程师思维"（9 个通过，排序对）/"不动产登记"（4 个通过，top1 精确命中）/
# "微服务"（19 个通过，top 3 全对）都没有被误伤。
#
# 这依然只是拿有限样本校准出来的估计值，跟 _MIN_DENSE_SCORE 当初"只有
# 4 个查询词的证据"是同一类性质，换 reranker 模型、或者语料话题分布发生
# 大幅变化，需要重新用真实查询词测一遍——这次踩的坑已经说明"边界案例
# 只测最极端的两头是不够的"，以后调这个数字要多测几个"确实不相关但也
# 不是特别离谱"的中间地带案例，不能只看最好和最差两个极端。
# 2026-11 重新校准：重排序的输入从 220 字摘要改成"路径 + 完整 chunk"之后，分数
# 整体变了，上面这些案例的分数和旧的 -2.5 都不再适用。调参集上负例的最高分是
# -1.88，最难的正例最高分是 -1.02，所以门槛定在两者之间。两边只差不到 1 分，
# 负例也只有 5 条，这个数字还要靠留出集和后续真实查询继续验证。
_MIN_RERANK_SCORE = -1.5

# 文件名/路径这一路最多返回多少个文件。这一路只负责把"名字对得上"的文件送进候选，
# 太多的话，低分的文件会把向量检索找到的候选挤出去。
_PATH_SEARCH_LIMIT = 20

# 查询词里至少有这么大比例能在路径上对上，才算命中。"租房合同"和"房屋租赁合同"
# 只有"合同"对得上，比例是 1/3，所以不能定得比这更高。
_MIN_PATH_COVERAGE = 0.3


# 默认返回前多少条搜索结果。粗筛和重排序在截取前已经全部完成，调为 10 不会增加任何计算耗时，
# 同时能更好覆盖"某季度发票 / 某专题多篇文档"这类集合型查询。
DEFAULT_TOP_K = 10


def search_documents(
    query,
    embedder,
    reranker,
    db_path=DEFAULT_DB_PATH,
    top_k=DEFAULT_TOP_K,
    candidate_pool_size=DEFAULT_CANDIDATE_POOL_SIZE,
    reference_date=None,
    llm_base_url=None,
    enable_query_parse=True,
):
    """带结构化条件过滤的两阶段混合检索：先解析硬条件缩小文档范围，再做四路粗筛 + 精排。

    阶段零（条件拆解与硬过滤）：用 query_parser 拆出时间范围、文件格式、所在目录等硬条件。
    如果有硬条件，先在 document_metadata 表上过滤出满足全部条件的 allowed_doc_ids：
    - 在四路融合之前过滤，保证 30 个候选名额全部留给真正符合条件的文档（否则 60 多张 PDF
      发票会把要找的 Excel 表格或特定月份文件挤出候选池）；
    - 如果没有任何文档满足硬条件（比如搜"2023 年的餐饮发票"而库里最早是 2024 年），直接返回空，
      不拿其它年份或格式的文件凑数；
    - 后续粗筛和精排改用剥掉条件修饰词后的 topic_query（比如"2024年8月整理的 PTE 资料"剥成
      "PTE 资料"），避免正文里没写"2024年8月整理"的目标文档在精排时被误判低分。

    阶段一（粗筛，负责召回率，宁可多捞、不要漏掉）：向量语义相似度 +
    关键词精确匹配（FTS5 + bm25）+ 文件名/路径匹配 + 标签关键词匹配 四路结果按排名融合
    （Reciprocal Rank Fusion），取前 `candidate_pool_size` 个作为送去精排的候选池。

    阶段二（精排，负责精确度）：候选池交给 cross-encoder 重排序模型
    （reranker.py 的 LocalReranker），用重排序分数（见 _MIN_RERANK_SCORE）决定最终排序
    以及是否真正相关；唯一的例外是文件名完整包含查询的文件，见 _apply_filename_rule()。

    返回 (results, stats) 二元组，包含命中结果列表与详细耗时/计数统计。
    """
    import time

    if enable_query_parse:
        parsed_query = parse_search_query(
            query,
            reference_date=reference_date,
            llm_base_url=llm_base_url,
        )
    else:
        parsed_query = ParsedQuery(raw_query=query, topic_query=query, parser_status="disabled")

    effective_query = parsed_query.topic_query if parsed_query.has_filters else query

    with DocumentIndex(db_path) as index:
        model_id = index.get_model_id(embedder.info)
        if model_id is None:
            raise ValueError("当前 embedding 模型还没有对应的索引数据")

        t_filter = time.monotonic()
        if parsed_query.has_filters:
            allowed_doc_ids = index.filter_document_ids(
                date_from=parsed_query.date_from,
                date_to=parsed_query.date_to,
                date_type=parsed_query.date_type,
                doc_kinds=parsed_query.doc_kinds,
                location=parsed_query.location,
            )
        else:
            allowed_doc_ids = None
        filter_seconds = time.monotonic() - t_filter

        # 注意区分两种状态：
        # - allowed_doc_ids is None：查询没有带任何过滤条件，不限制范围，继续全库检索；
        # - len(allowed_doc_ids) == 0：查询带了过滤条件，但库里 0 个文档满足，直接短路返回空。
        # 不能简写成 `if not allowed_doc_ids:`，因为 Python 里 None 和空集合 set() 都是假值。
        if allowed_doc_ids is not None and len(allowed_doc_ids) == 0:
            return [], {
                "query_parse_seconds": parsed_query.parse_seconds,
                "filter_seconds": filter_seconds,
                "parsed_query": parsed_query.to_dict(),
                "filtered_doc_count": 0,
                "query_embed_seconds": 0.0,
                "rerank_seconds": 0.0,
                "candidate_pool_size": 0,
                "vector_search_seconds": 0.0,
                "keyword_search_seconds": 0.0,
                "tag_search_seconds": 0.0,
                "path_search_seconds": 0.0,
                "chunk_count": 0,
                "top1_score": None,
                "document_count": 0,
                "folded_count": 0,
                "dense_hit_count": 0,
                "sparse_hit_count": 0,
                "tag_hit_count": 0,
                "path_hit_count": 0,
            }

        # 纯条件列举查询（如"个人技术文档输出文件夹里的 HTML 网页"）：用户没有给任何内容主题词，
        # 所有过滤条件已经在 allowed_doc_ids 里精确兑现，直接按时间倒序列出并做同源折叠，不再送重排序误杀。
        if allowed_doc_ids is not None and parsed_query.is_pure_filter:
            pure_rows = index.list_documents_for_pure_filter(allowed_doc_ids)
            raw_items = [
                SearchResult(
                    path=row["path"],
                    score=1.0,
                    chunk_index=row["chunk_index"],
                    text=row["chunk_text"],
                )
                for row in pure_rows
            ]
            deduped = _prioritize_and_fold_results(
                query,
                raw_items,
                requested_doc_kinds=parsed_query.doc_kinds,
            )
            results = deduped[:top_k]
            return results, {
                "query_parse_seconds": parsed_query.parse_seconds,
                "filter_seconds": filter_seconds,
                "parsed_query": parsed_query.to_dict(),
                "filtered_doc_count": len(allowed_doc_ids),
                "query_embed_seconds": 0.0,
                "rerank_seconds": 0.0,
                "candidate_pool_size": len(raw_items),
                "vector_search_seconds": 0.0,
                "keyword_search_seconds": 0.0,
                "tag_search_seconds": 0.0,
                "path_search_seconds": 0.0,
                "chunk_count": 0,
                "top1_score": results[0].score if results else None,
                "document_count": len(deduped),
                "folded_count": len(raw_items) - len(deduped),
                "dense_hit_count": 0,
                "sparse_hit_count": 0,
                "tag_hit_count": 0,
                "path_hit_count": 0,
            }

        t0 = time.monotonic()
        query_vector = embedder.embed_query(effective_query)
        query_embed_seconds = time.monotonic() - t0

        t1 = time.monotonic()
        dense_ranking, chunk_count = _dense_search(
            index, model_id, query_vector, embedder.info.normalized, allowed_doc_ids=allowed_doc_ids
        )
        dense_seconds = time.monotonic() - t1

        t2 = time.monotonic()
        sparse_ranking = _sparse_search(index, effective_query, allowed_doc_ids=allowed_doc_ids)
        sparse_seconds = time.monotonic() - t2

        t3 = time.monotonic()
        tag_ranking = _tag_search(index, effective_query, allowed_doc_ids=allowed_doc_ids)
        tag_seconds = time.monotonic() - t3

        t5 = time.monotonic()
        path_ranking = _path_search(index, effective_query, allowed_doc_ids=allowed_doc_ids)
        path_seconds = time.monotonic() - t5

    candidates = _rrf_merge(dense_ranking, sparse_ranking, path_ranking, tag_ranking)[:candidate_pool_size]

    t4 = time.monotonic()
    reranked_all = _rerank(reranker, effective_query, candidates)  # 完整排序，还没过滤
    rerank_seconds = time.monotonic() - t4

    reranked = _apply_filename_rule(query, reranked_all)
    deduped = _prioritize_and_fold_results(
        query,
        reranked,
        requested_doc_kinds=parsed_query.doc_kinds,
    )
    results = deduped[:top_k]

    stats = {
        "query_parse_seconds": parsed_query.parse_seconds,
        "filter_seconds": filter_seconds,
        "parsed_query": parsed_query.to_dict(),
        "filtered_doc_count": len(allowed_doc_ids) if allowed_doc_ids is not None else None,
        "query_embed_seconds": query_embed_seconds,
        "rerank_seconds": rerank_seconds,
        "candidate_pool_size": len(candidates),
        "vector_search_seconds": dense_seconds,
        "keyword_search_seconds": sparse_seconds,
        "tag_search_seconds": tag_seconds,
        "path_search_seconds": path_seconds,
        "chunk_count": chunk_count,
        "top1_score": reranked_all[0].score if reranked_all else None,
        "document_count": len(deduped),
        "folded_count": len(reranked) - len(deduped),
        "dense_hit_count": len(dense_ranking),
        "sparse_hit_count": len(sparse_ranking),
        "tag_hit_count": len(tag_ranking),
        "path_hit_count": len(path_ranking),
    }

    return results, stats


def _dense_search(index, model_id, query_vector, normalized, allowed_doc_ids=None):
    """向量检索：把全部 chunk 向量一次性拼成一个矩阵，跟 query 向量做一次批量
    矩阵乘法算余弦相似度，不是之前那种逐行 Python 循环手算点积再比较——语料
    一大，矩阵运算比 Python 循环快得多。

    同一个文档命中好几个 chunk 时只保留分数最高的那个，返回按分数从高到低
    排好序的全部文档——不在这里对原始相似度做任何硬性门槛过滤（早期版本
    在这里卡过 _MIN_DENSE_SCORE=0.5，已经撤掉，见上面 DEFAULT_CANDIDATE_
    POOL_SIZE 的注释）。这一路只负责"粗筛、尽量别漏掉"，"够不够真的相关"
    这个判断完全交给后面的重排序模型。
    """
    if allowed_doc_ids is None:
        rows = list(index.iter_search_vectors(model_id))
    else:
        rows = [r for r in index.iter_search_vectors(model_id) if r["document_id"] in allowed_doc_ids]
    if not rows:
        return [], 0

    # (N, dimension) 的矩阵，N 是全部 chunk 数——每一行是一个 chunk 的向量。
    vectors = np.array(
        [np.frombuffer(row["vector"], dtype=np.float32) for row in rows],
        dtype=np.float32,
    )
    query_vec = np.asarray(query_vector, dtype=np.float32)

    if normalized:
        # 向量都是单位向量时，点积本身就是余弦相似度，vectors @ query_vec
        # 一次矩阵乘法就是全部 N 个 chunk 各自跟 query 的点积。
        scores = np.clip(vectors @ query_vec, 0.0, 1.0)
    else:
        vec_norms = np.linalg.norm(vectors, axis=1)
        query_norm = np.linalg.norm(query_vec)
        denom = vec_norms * query_norm
        denom = np.where(denom == 0, 1.0, denom)  # 避免除以 0
        scores = np.clip((vectors @ query_vec) / denom, 0.0, 1.0)

    best_by_document = {}
    for row, score in zip(rows, scores.tolist()):
        doc_id = row["document_id"]
        current = best_by_document.get(doc_id)
        if current is None or score > current[0]:
            best_by_document[doc_id] = (
                score,
                SearchResult(
                    path=row["path"],
                    score=score,
                    chunk_index=row["chunk_index"],
                    text=row["chunk_text"],
                ),
            )

    ranking = sorted(best_by_document.items(), key=lambda item: item[1][0], reverse=True)
    return [(doc_id, result) for doc_id, (_, result) in ranking], len(rows)


def _build_fts_query(query):
    """给查询的每个词加上双引号，让 FTS5 只把它们当成普通文字。

    "m-flo" 里的 - 是 FTS5 的语法字符，不加引号会报错，这一路就被悄悄跳过了。
    词之间用空格连接，含义是"每个词都要出现"，跟以前不加引号时一样。词里本身的双引号
    按 FTS5 的规则写成两个。

    试过把查询拆成三字一组、任意一组命中就算候选（实验 C），调参集上没有用例的名次变好，
    R@10 反而从 0.87 降到 0.86：命中太多，无关文件把好文件挤出了前 30 个候选。
    数据见 docs/retrieval_optimization_log.md。
    """
    return " ".join('"' + word.replace('"', '""') + '"' for word in query.split())


def _sparse_search(index, query, allowed_doc_ids=None):
    """关键词检索：按文档聚合（同一文档命中多个 chunk，只保留 bm25 分数最好的
    那个），返回按 bm25 从好到坏排好序的 (document_id, SearchResult) 列表。
    bm25 越小代表匹配度越高，这里"更好"的判断是 <，跟向量那边的 > 刚好相反，
    别看错方向——真实测过验证过这个符号约定，不是凭直觉猜的。
    """
    fts_query = _build_fts_query(query)
    if not fts_query:
        return []
    rows = index.search_keyword_chunks(fts_query)
    best_by_document = {}
    for row in rows:
        doc_id = row["document_id"]
        if allowed_doc_ids is not None and doc_id not in allowed_doc_ids:
            continue
        current = best_by_document.get(doc_id)
        if current is None or row["bm25_score"] < current[0]:
            best_by_document[doc_id] = (
                row["bm25_score"],
                SearchResult(
                    path=row["path"],
                    score=row["bm25_score"],
                    chunk_index=row["chunk_index"],
                    text=row["chunk_text"],
                ),
            )

    ranking = sorted(best_by_document.items(), key=lambda item: item[1][0])
    return [(doc_id, result) for doc_id, (_, result) in ranking]


def _tag_search(index, query, allowed_doc_ids=None):
    """标签关键词检索：一份文档只有一行索引记录（不像 chunk 那样一份文档
    可能命中好几行），不需要像 _sparse_search() 那样按文档聚合去重。
    展示用的"文本"是命中的标签原文，不是某一段正文——这份结果的价值本来
    就是"这份文档整体被打上了什么标签"，不是"文档里某一句话写了什么"。
    """
    fts_query = _build_fts_query(query)
    if not fts_query:
        return []
    rows = index.search_document_tags(fts_query)
    ranking = []
    for row in rows:
        if allowed_doc_ids is not None and row["document_id"] not in allowed_doc_ids:
            continue
        ranking.append((
            row["document_id"],
            SearchResult(
                path=row["path"],
                score=row["bm25_score"],
                chunk_index=-1,
                text=f"[标签命中] {row['tags_text']}",
            ),
        ))
    return ranking


def _query_tokens(query):
    """把查询拆成用来匹配路径的词：英文和数字按整词，中文按相邻两个字。

    中文不做真正的分词（不想为这个多加一个依赖），两个字一组已经够用：
    "租房合同"拆成 租房、房合、合同，其中"合同"能对上"房屋租赁合同.pdf"。
    "房合"这种没有意义的组合基本对不上任何文件名，只是让比例低一点，不会造成误命中。
    """
    query = query.lower()
    tokens = re.findall(r"[a-z0-9][a-z0-9._-]*", query)
    for run in re.findall(r"[\u4e00-\u9fff]+", query):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return list(dict.fromkeys(tokens))  # 去重，并保持原来的顺序


def _token_in_text(token, text):
    """英文和数字要从单词开头匹配，否则"ai"会命中"taichi"，但"agent"仍能命中"agents"。
    中文没有单词边界，直接判断是否包含。"""
    if token.isascii():
        return re.search(rf"(?<![a-z0-9]){re.escape(token)}", text) is not None
    return token in text


def _path_search(index, query, allowed_doc_ids=None):
    """文件名/路径检索：解决"正文里搜不到，但名字一看就是"的文件，比如提取不出文字的
    扫描版 PDF，向量和关键词两路根本看不到它们。

    打分：查询词在文件名（不含后缀）里对上算 1 分，在所在目录链路里对上算 0.5 分，再除以总词数。
    目录部分直接复用数据库 document_metadata.dir_path 与 volume_label（由
    searchable_folder_text 统一处理），不再每次手工切路径最后三段，因此多层嵌套的子目录
    和外置卷标都能参与匹配，也不会误命中系统用户名。
    """
    tokens = _query_tokens(query)
    if not tokens:
        return []

    scored = []
    for row in index.list_searchable_paths():
        if allowed_doc_ids is not None and row["document_id"] not in allowed_doc_ids:
            continue
        name = Path(row["path"]).stem.lower()
        folders = searchable_folder_text(row["dir_path"], row["volume_label"])
        points = 0.0
        for token in tokens:
            if _token_in_text(token, name):
                points += 1.0
            elif _token_in_text(token, folders):
                points += 0.5
        coverage = points / len(tokens)
        if coverage >= _MIN_PATH_COVERAGE:
            scored.append((coverage, row))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        (
            row["document_id"],
            # text 留空：有正文的文档也会出现在向量那一路，_rrf_merge 会优先用那边的
            # chunk；真正留空的，只有提取不出文字的文件，重排序时只看它的路径。
            SearchResult(path=row["path"], score=coverage, chunk_index=-1, text=""),
        )
        for coverage, row in scored[:_PATH_SEARCH_LIMIT]
    ]


def _rerank(reranker, query, candidates):
    """对 RRF 粗筛出来的候选池做精排：每个候选的"路径 + 完整 chunk"（见
    _rerank_input）跟查询一起喂给重排序模型，重排序自己给出的分数直接
    替换掉候选原本的 RRF 分数（不再是
    "排名贡献值的累加"这种没有直接意义的数字，是重排序模型真正判断出来
    的"这俩有多相关"），按这个新分数从高到低排序。

    返回**完整**的排好序的列表，不在这里过滤——过滤（_MIN_RERANK_SCORE）
    挪到调用方做，是因为回归测试脚本需要看到完整排序（包括没通过门槛的
    候选），才能算出"第一名和第二名分差多大"这类诊断信号，如果在这里就
    把没通过门槛的候选丢掉，这个信号就没法算了。
    """
    if not candidates:
        return []

    texts = [_rerank_input(c) for c in candidates]
    scores = reranker.score(query, texts)

    scored = [
        SearchResult(path=c.path, score=score, chunk_index=c.chunk_index, text=c.text)
        for c, score in zip(candidates, scores)
    ]
    scored.sort(key=lambda r: r.score, reverse=True)
    return scored


def _filename_contains_query(query, path):
    """文件名是否完整包含整个查询（忽略大小写和空格），比如查询"注销 Apple ID"
    和文件名"注销Apple ID的访问代码.txt"。不看后缀。"""
    normalized_query = "".join(query.lower().split())
    normalized_name = "".join(Path(path).stem.lower().split())
    return bool(normalized_query) and normalized_query in normalized_name


def _apply_filename_rule(query, reranked_all):
    """按门槛过滤，但文件名完整包含查询的文件不受门槛限制，并排在最前面。

    真实案例：查"身份证"时，"身份证正反面.pdf"是扫描件，没有正文，重排序模型只能看到
    路径，只给了 -3.02 分，被门槛过滤掉，第 1 名反而是一份赴日申请表。文件名包含了整个
    查询，已经是很强的证据，不需要再靠模型判断。

    Python 的排序是稳定的，所以两组文件内部仍然保持重排序的分数顺序。
    """
    kept = [
        r for r in reranked_all
        if r.score >= _MIN_RERANK_SCORE or _filename_contains_query(query, r.path)
    ]
    kept.sort(key=lambda r: not _filename_contains_query(query, r.path))  # False 排在 True 前面
    return kept


# 机器导出的原始对话备份与运行日志后缀。用户日常检索时更希望先看到整理成文的正式文档
# （.md/.pdf/.docx/.xlsx/.pptx/.txt/.html 等），而不是几百上千条堆在一起的原始 JSON 导出；
# 但如果某个话题只存在于原始 JSON 备份里、没有任何正式文档命中，仍保留高置信度结果兜底展示。
_RAW_EXPORT_EXTENSIONS = {".json", ".jsonl", ".log"}

# 当用户未明确点名搜 JSON/日志（且非文件名精确命中）时，原始导出文件需要达到的独立精排门槛。
# 原因：conversations.json 等长对话备份什么话题都顺嘴聊过，很容易在近领域负例（如 X07 量子计算 -1.24、
# X11 小程序入门 -0.65）里擦过正式文档的 -1.5 宽松门槛冒头误报；而真正聊透某个话题的对话备份分数都在
# 0.0 以上（实测如 N10 +0.55、T08 +1.88、N03 +4.39），卡 0.0 能精准滤掉擦边球误报且不伤真实兜底。
_MIN_RAW_FALLBACK_RERANK_SCORE = 0.0

# 跨文件判定"命中片段一字不差的重复副本"时的最小去空白字符数。
# 过短的一行小标题（比如两章教程里都写了同一句二级标题）不算整段重复，设 80 字避开偶发短句撞车。
_MIN_EXACT_FOLD_CHARS = 80

_EXPLICIT_RAW_QUERY_PATTERN = re.compile(r"(?i)(?<![a-z0-9])(?:jsonl?|log)(?![a-z0-9])")


def _explicitly_requests_raw_export(query, requested_doc_kinds=()):
    """判断用户这次查询是否明确点名要找 JSON / 日志等原始数据文件。"""
    normalized_kinds = {str(k).strip().lower().lstrip(".") for k in (requested_doc_kinds or ())}
    if normalized_kinds & {"json", "jsonl", "data", "log"}:
        return True
    return _EXPLICIT_RAW_QUERY_PATTERN.search(query or "") is not None


def _normalized_chunk_for_fold(result):
    """提取用于"完全一致片段折叠"的净文本；无正文、标签命中或过短片段返回空串（不参与跨文件折叠）。"""
    if result.chunk_index < 0 or not result.text or result.text.startswith("[标签命中]"):
        return ""
    compact = re.sub(r"\s+", "", result.text)
    if len(compact) < _MIN_EXACT_FOLD_CHARS:
        return ""
    return compact


def _prioritize_and_fold_results(query, kept_results, requested_doc_kinds=()):
    """精排后的两步展示层收敛：1) 正式文档优先、原始 JSON/日志后置；2) 确定性同源/重复折叠。

    为什么要严格区分"排名后置"和"折叠"两件事：
    1. 排名后置（针对 .json/.jsonl/.log）：长对话 JSON 往往因为包含口语问答原话，重排序分数比提炼后的
       正式技术笔记更高（如 N10、N11、T08），但它和正式笔记并不是"同一份文件的两个版本"，不能硬塞进某篇
       笔记名下当副本。正确做法是在用户未点名搜 JSON/log 时，让通过门槛的人类正式文档排在前面，原始导出
       退到正式文档后面；若全库只有 JSON 命中（0 份正式文档），JSON 自然留在第 1 名兜底。
    2. 确定性折叠（写入主结果的 folded_paths）：只对"100% 确定装的是同一份内容"的候选收起坑位：
       - 标准 A（同目录同名"双胞胎格式"）：同一文件夹下、去扩展名后的文件名相同（如同一份笔记的 .md 与 .pdf）；
       - 标准 B（命中片段完全一致的重复副本）：两份文件命中的正文片段去空白后一字不差（如同一张电子发票或
         身份证扫描件存了两处，或单项目 JSON 与 conversations.json 总表命中了同一段对话）。
       故意不用"相似度 >= 75%/90%"这类模糊阈值：真实语料验证发现，不同季度的《研发部经费申请表.xlsx》因为
       共用表格模板，5-gram 重合度高达 98.2%，模糊折叠会把不同季度的独立报表误折成一份。
    """
    if not kept_results:
        return []

    ordered = list(kept_results)
    if not _explicitly_requests_raw_export(query, requested_doc_kinds):
        ordered = [
            item for item in ordered
            if (
                Path(item.path).suffix.lower() not in _RAW_EXPORT_EXTENSIONS
                or _filename_contains_query(query, item.path)
                or item.score >= _MIN_RAW_FALLBACK_RERANK_SCORE
            )
        ]

        def _priority_tier(item):
            is_exact_name = _filename_contains_query(query, item.path)
            is_raw = Path(item.path).suffix.lower() in _RAW_EXPORT_EXTENSIONS
            if is_exact_name and not is_raw:
                return 0
            if is_exact_name and is_raw:
                return 1
            if not is_raw:
                return 2
            return 3

        # Python Timsort 是稳定排序：同一优先级梯队内部，完全保持原有的重排序分数从高到低顺序。
        ordered.sort(key=_priority_tier)

    primary_results = []
    primary_meta = []  # [(parent_dir, stem_lower, norm_chunk), ...]

    for candidate in ordered:
        cand_path = Path(candidate.path)
        cand_parent = cand_path.parent
        cand_stem = cand_path.stem.lower()
        cand_norm = _normalized_chunk_for_fold(candidate)

        folded_into = None
        for idx, (prim_parent, prim_stem, prim_norm) in enumerate(primary_meta):
            primary = primary_results[idx]
            if candidate.path == primary.path:
                folded_into = primary
                break
            is_same_stem_twin = (cand_parent == prim_parent and cand_stem == prim_stem)
            is_exact_chunk_copy = bool(cand_norm and prim_norm and cand_norm == prim_norm)
            if is_same_stem_twin or is_exact_chunk_copy:
                folded_into = primary
                break

        if folded_into is not None:
            for p in [candidate.path, *candidate.folded_paths]:
                if p != folded_into.path and p not in folded_into.folded_paths:
                    folded_into.folded_paths.append(p)
        else:
            cloned = SearchResult(
                path=candidate.path,
                score=candidate.score,
                chunk_index=candidate.chunk_index,
                text=candidate.text,
                folded_paths=list(candidate.folded_paths),
            )
            primary_results.append(cloned)
            primary_meta.append((cand_parent, cand_stem, cand_norm))

    return primary_results


def _rerank_input(candidate):
    """拼出重排序模型看到的文本：路径的最后三段 + 完整 chunk。

    文件名和所在文件夹经常就是最直接的线索，比如"2025二季度发票/餐饮3.pdf"，
    正文里反而没有"二季度"这几个字。路径放在最前面，这样正文太长被模型截断时，
    路径也不会被截掉。只取最后三段，是因为更前面的用户主目录这些部分没有意义。
    """
    path_tail = "/".join(Path(candidate.path).parts[-3:])
    return f"{path_tail}\n{candidate.text}"


def _rrf_merge(*rankings):
    """把任意多路排名（每一路都是排好序的 (doc_id, SearchResult) 列表）融合成
    一份排名，不限定两路——三路（向量+关键词+标签）、以后想加第四路，直接
    多传一个参数进来就行，不需要再新增一段几乎一样的循环。

    scores 存的是"名次贡献值的累加"，不是原始的向量相似度或 bm25 分数——各路
    的原始分数单位、方向都不一样（向量是 0~1 越大越好，bm25 无界越小越好），
    从来没有被直接相加过。真正参与相加的，是每一路各自已经排好序之后的
    "排第几名"（rank，从 0 开始），用同一个公式 1/(_RRF_K + rank + 1) 转成
    "贡献值"——排名越靠前贡献值越大，这个贡献值才是各路统一的"货币"。
    scores.get(doc_id, 0.0) 拿的是这个文档在别的路里可能已经累积下来的贡献值
    （没有就是 0.0），所以同一个文档如果好几路都命中，会在这里被自然地
    "叠加"起来，不需要额外判断。

    展示用的片段按 rankings 参数的传入顺序决定优先级——排在前面的那一路
    如果命中了这份文档，就用它的片段展示；后面几路的 setdefault 只在前面
    都没命中这份文档时才会生效。调用方按"最想展示哪路的片段"来决定传参顺序
    （目前是向量 > 关键词 > 文件名/路径 > 标签。文件名这一路没有正文，
    标签这一路给的是标签原文，不是正文片段，所以都排在后面）。
    """
    scores = {}
    display_result = {}

    for ranking in rankings:
        for rank, (doc_id, result) in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
            display_result.setdefault(doc_id, result)

    ranked_ids = sorted(scores.keys(), key=lambda doc_id: scores[doc_id], reverse=True)
    merged = []
    for doc_id in ranked_ids:
        result = display_result[doc_id]
        merged.append(SearchResult(
            path=result.path,
            score=scores[doc_id],
            chunk_index=result.chunk_index,
            text=result.text,
        ))
    return merged


def compact_text(text, max_chars=220):
    """把 chunk 文本压成适合 CLI 展示的一行摘要。"""

    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[:max_chars].rstrip() + "..."
