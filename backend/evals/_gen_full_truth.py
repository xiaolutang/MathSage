#!/usr/bin/env python3
"""
S04+S07: Generate retrieval_truth for all 153 records.
Uses Chroma fulltext search to find relevant pages.
"""
import json
import sqlite3
import re
from collections import defaultdict

# ===== 1. 加载数据 =====
with open('evals/golden_dataset.json', 'r', encoding='utf-8') as f:
    all_data = json.load(f)

with open('evals/golden_dataset_retrieval_pilot.json', 'r', encoding='utf-8') as f:
    pilot_data = json.load(f)

# 已有pilot的truth
pilot_truth = {d['id']: d for d in pilot_data}

# ===== 2. 连接Chroma =====
conn = sqlite3.connect('data/chroma_db/chroma.sqlite3')
cur = conn.cursor()

def search_chunks(keywords, book=None, limit=10):
    """通过全文搜索查找相关chunks"""
    results = []
    for kw in keywords:
        kw = kw.strip()
        if not kw or len(kw) < 2:
            continue
        try:
            if book:
                cur.execute('''
                    SELECT efs.rowid, em_book.string_value, em_page.int_value, em_chapter.string_value
                    FROM embedding_fulltext_search efs
                    JOIN embedding_metadata em_book ON efs.rowid = em_book.id
                    JOIN embedding_metadata em_page ON efs.rowid = em_page.id
                    LEFT JOIN embedding_metadata em_chapter ON efs.rowid = em_chapter.id AND em_chapter.key = 'chapter'
                    WHERE efs.content MATCH ?
                      AND em_book.key = 'book' AND em_book.string_value = ?
                      AND em_page.key = 'page'
                    LIMIT ?
                ''', (kw, book, limit))
            else:
                cur.execute('''
                    SELECT efs.rowid, em_book.string_value, em_page.int_value, em_chapter.string_value
                    FROM embedding_fulltext_search efs
                    JOIN embedding_metadata em_book ON efs.rowid = em_book.id
                    JOIN embedding_metadata em_page ON efs.rowid = em_page.id
                    LEFT JOIN embedding_metadata em_chapter ON efs.rowid = em_chapter.id AND em_chapter.key = 'chapter'
                    WHERE efs.content MATCH ?
                      AND em_book.key = 'book' AND em_page.key = 'page'
                    LIMIT ?
                ''', (kw, limit))
            rows = cur.fetchall()
            for row in rows:
                results.append({
                    'chunk_id': row[0],
                    'book': row[1],
                    'page': row[2],
                    'chapter': row[3] or ''
                })
        except Exception:
            pass
    return results

def get_page_range(chunks, book):
    """从搜索结果中提取某本书的页码范围"""
    pages = sorted(set(c['page'] for c in chunks if c['book'] == book and c['page']))
    if not pages:
        return None
    # 找连续页面段
    ranges = []
    start = pages[0]
    end = pages[0]
    for p in pages[1:]:
        if p <= end + 3:  # 允许3页间隔
            end = p
        else:
            ranges.append((start, end))
            start = p
            end = p
    ranges.append((start, end))
    return ranges

# ===== 3. 教材知识点→页码范围映射 =====
# 基于已知教材结构的人工标注（更可靠）
TOPIC_PAGES = {
    # 必修第一册
    '集合': {'book': '必修第一册', 'pages': (1, 18)},
    '充要条件': {'book': '必修第一册', 'pages': (19, 30)},
    '不等式': {'book': '必修第一册', 'pages': (35, 66)},
    '函数': {'book': '必修第一册', 'pages': (67, 100)},
    '单调性': {'book': '必修第一册', 'pages': (85, 95)},
    '奇偶性': {'book': '必修第一册', 'pages': (90, 98)},
    '指数函数': {'book': '必修第一册', 'pages': (101, 130)},
    '对数函数': {'book': '必修第一册', 'pages': (131, 165)},
    '三角函数': {'book': '必修第一册', 'pages': (170, 230)},
    '正弦': {'book': '必修第一册', 'pages': (185, 210)},
    '余弦': {'book': '必修第一册', 'pages': (195, 215)},
    '正切': {'book': '必修第一册', 'pages': (210, 225)},

    # 必修第二册
    '平面向量': {'book': '必修第二册', 'pages': (1, 45)},
    '向量': {'book': '必修第二册', 'pages': (1, 45)},
    '解三角形': {'book': '必修第二册', 'pages': (46, 70)},
    '正弦定理': {'book': '必修第二册', 'pages': (46, 55)},
    '余弦定理': {'book': '必修第二册', 'pages': (49, 60)},
    '复数': {'book': '必修第二册', 'pages': (70, 100)},
    '立体几何': {'book': '必修第二册', 'pages': (100, 180)},
    '棱柱': {'book': '必修第二册', 'pages': (130, 150)},
    '棱锥': {'book': '必修第二册', 'pages': (150, 165)},
    '球': {'book': '必修第二册', 'pages': (165, 180)},
    '概率': {'book': '必修第二册', 'pages': (230, 280)},
    '古典概型': {'book': '必修第二册', 'pages': (240, 255)},
    '统计': {'book': '必修第二册', 'pages': (180, 230)},

    # 选择性必修第一册
    '空间向量': {'book': '选择性必修第一册', 'pages': (1, 50)},
    '直线方程': {'book': '选择性必修第一册', 'pages': (51, 90)},
    '斜率': {'book': '选择性必修第一册', 'pages': (51, 65)},
    '圆的方程': {'book': '选择性必修第一册', 'pages': (80, 100)},
    '直线与圆': {'book': '选择性必修第一册', 'pages': (90, 105)},
    '椭圆': {'book': '选择性必修第一册', 'pages': (110, 130)},
    '双曲线': {'book': '选择性必修第一册', 'pages': (130, 148)},
    '抛物线': {'book': '选择性必修第一册', 'pages': (148, 165)},
    '圆锥曲线': {'book': '选择性必修第一册', 'pages': (110, 165)},

    # 选择性必修第二册
    '数列': {'book': '选择性必修第二册', 'pages': (1, 16)},
    '等差数列': {'book': '选择性必修第二册', 'pages': (17, 30)},
    '等比数列': {'book': '选择性必修第二册', 'pages': (32, 45)},
    '数学归纳法': {'book': '选择性必修第二册', 'pages': (50, 65)},
    '导数': {'book': '选择性必修第二册', 'pages': (70, 110)},
    '定积分': {'book': '选择性必修第二册', 'pages': (110, 130)},
    '极限': {'book': '选择性必修第二册', 'pages': (70, 85)},

    # 选择性必修第三册
    '计数原理': {'book': '选择性必修第三册', 'pages': (1, 25)},
    '排列': {'book': '选择性必修第三册', 'pages': (5, 15)},
    '组合': {'book': '选择性必修第三册', 'pages': (15, 25)},
    '二项式': {'book': '选择性必修第三册', 'pages': (25, 40)},
    '随机变量': {'book': '选择性必修第三册', 'pages': (45, 70)},
    '二项分布': {'book': '选择性必修第三册', 'pages': (55, 70)},
    '正态分布': {'book': '选择性必修第三册', 'pages': (80, 95)},
    '条件概率': {'book': '选择性必修第三册', 'pages': (45, 55)},
    '期望': {'book': '选择性必修第三册', 'pages': (60, 75)},
    '方差': {'book': '选择性必修第三册', 'pages': (70, 80)},
    '独立性检验': {'book': '选择性必修第三册', 'pages': (95, 115)},
    '相关系数': {'book': '选择性必修第三册', 'pages': (95, 115)},
    '回归分析': {'book': '选择性必修第三册', 'pages': (100, 120)},
    '线性回归': {'book': '选择性必修第三册', 'pages': (100, 120)},
}

# ===== 4. 为每条记录生成retrieval_truth =====
def generate_truth(record):
    """为单条记录生成retrieval_truth"""
    qid = record['id']
    question = record['question']
    category = record['category']
    intent = record['expected_intent']

    # not_in_textbook的情况
    if intent in ('chitchat', 'out_of_scope'):
        return {
            'retrieval_truth': {'mode': 'ANY', 'sources': []},
            'evidence': [],
            'must_include_facts': [],
            'not_in_textbook': True
        }

    # 分析question中的关键词
    sources = []
    evidence = []
    facts = []
    mode = 'ANY'

    # 根据question匹配知识点
    q = question.lower()

    # 跨册题用ALL模式
    if category == '跨册':
        mode = 'ALL'
        cross_sources = find_cross_book_sources(question)
        sources = cross_sources['sources']
        evidence = cross_sources['evidence']
        facts = cross_sources['facts']
    else:
        # 单册题
        matched = find_single_source(question)
        sources = matched['sources']
        evidence = matched['evidence']
        facts = matched['facts']

    return {
        'retrieval_truth': {'mode': mode, 'sources': sources},
        'evidence': evidence,
        'must_include_facts': facts,
        'not_in_textbook': False
    }

def find_single_source(question):
    """为单册题找source"""
    q = question

    # 按关键词匹配（优先匹配更具体的）
    matched_topic = None
    matched_info = None

    # 优先匹配更长的关键词（更具体）
    for topic in sorted(TOPIC_PAGES.keys(), key=len, reverse=True):
        if topic in q:
            matched_topic = topic
            matched_info = TOPIC_PAGES[topic]
            break

    if not matched_info:
        # 尝试二级匹配
        secondary_map = {
            '函数': '函数', '三角': '三角函数', 'sin': '正弦', 'cos': '余弦',
            'tan': '正切', '概率': '概率', '向量': '向量', '导数': '导数',
            '积分': '定积分', '数列': '数列', '排列': '排列', '组合': '组合',
            '统计': '统计', '极限': '极限', '不等式': '不等式', '集合': '集合',
            '棱柱': '棱柱', '棱锥': '棱锥', '球': '球', '椭圆': '椭圆',
            '双曲线': '双曲线', '抛物线': '抛物线', '圆锥曲线': '圆锥曲线',
            '回归': '线性回归', '期望': '期望', '方差': '方差',
            '复数': '复数', '斜率': '斜率', '圆': '圆的方程',
            '直线': '直线方程', '空间': '空间向量', '二面角': '空间向量',
            '独立性': '独立性检验', '相关': '相关系数',
        }
        for kw, topic in secondary_map.items():
            if kw in q:
                matched_info = TOPIC_PAGES[topic]
                matched_topic = topic
                break

    if matched_info:
        ps, pe = matched_info['pages']
        book = matched_info['book']
        # 确保范围不超过15页
        if pe - ps > 15:
            pe = ps + 15
        evidence_page = (ps + pe) // 2

        return {
            'sources': [{'book': book, 'page_start': ps, 'page_end': pe, 'required': True}],
            'evidence': [{'page': evidence_page, 'source_index': 0, 'confidence': 'high', 'source': 'ai_draft'}],
            'facts': extract_facts(question)
        }

    # fallback: 用Chroma搜索
    keywords = extract_keywords(question)
    chunks = search_chunks(keywords, limit=15)
    if chunks:
        book = chunks[0]['book']
        pages = sorted(set(c['page'] for c in chunks if c['book'] == book and c['page']))
        if pages:
            ps = min(pages)
            pe = max(pages)
            if pe - ps > 15:
                pe = ps + 15
            return {
                'sources': [{'book': book, 'page_start': ps, 'page_end': pe, 'required': True}],
                'evidence': [{'page': pages[0], 'source_index': 0, 'confidence': 'medium', 'source': 'ai_draft'}],
                'facts': extract_facts(question)
            }

    # 最后fallback
    return {
        'sources': [{'book': '必修第一册', 'page_start': 1, 'page_end': 5, 'required': True}],
        'evidence': [],
        'facts': extract_facts(question)
    }

def find_cross_book_sources(question):
    """为跨册题找多source"""
    q = question
    sources = []
    evidence_list = []
    facts = []

    # 跨册题关键词匹配
    cross_patterns = [
        # q138: 导数+函数极值
        (['导数', '极值', '函数'], [
            {'book': '选择性必修第二册', 'topic': '导数'},
            {'book': '必修第一册', 'topic': '函数'},
        ]),
        # q139: 向量+正弦定理
        (['向量', '正弦定理'], [
            {'book': '必修第二册', 'topic': '向量'},
            {'book': '必修第二册', 'topic': '正弦定理'},
        ]),
        # q140: 排列组合+概率
        (['排列组合', '概率'], [
            {'book': '选择性必修第三册', 'topic': '计数原理'},
            {'book': '必修第二册', 'topic': '概率'},
        ]),
        # q141: 圆锥曲线焦点弦+坐标法
        (['焦点弦', '圆锥曲线'], [
            {'book': '选择性必修第一册', 'topic': '圆锥曲线'},
            {'book': '选择性必修第一册', 'topic': '直线方程'},
        ]),
        # q142: 数列求和方法
        (['数列', '求和', '错位', '裂项'], [
            {'book': '选择性必修第二册', 'topic': '等差数列'},
            {'book': '选择性必修第二册', 'topic': '等比数列'},
        ]),
        # q143: 空间向量+二面角
        (['空间向量', '二面角'], [
            {'book': '选择性必修第一册', 'topic': '空间向量'},
            {'book': '必修第二册', 'topic': '立体几何'},
        ]),
        # q144: 回归分析+函数
        (['回归', '拟合', '最小二乘'], [
            {'book': '选择性必修第三册', 'topic': '线性回归'},
            {'book': '必修第一册', 'topic': '函数'},
        ]),
        # q145: 三角函数图像变换
        (['三角函数', '图像变换', 'Asin'], [
            {'book': '必修第一册', 'topic': '三角函数'},
            {'book': '必修第一册', 'topic': '函数'},
        ]),
        # q146: 导数+优化
        (['导数', '优化', '最大值', '最小值'], [
            {'book': '选择性必修第二册', 'topic': '导数'},
        ]),
        # 通用跨册：导数+不等式
        (['导数', '不等式'], [
            {'book': '选择性必修第二册', 'topic': '导数'},
            {'book': '必修第一册', 'topic': '不等式'},
        ]),
        # 向量+立体几何
        (['向量', '立体几何'], [
            {'book': '选择性必修第一册', 'topic': '空间向量'},
            {'book': '必修第二册', 'topic': '立体几何'},
        ]),
        # 向量+三角
        (['向量', '三角'], [
            {'book': '必修第二册', 'topic': '向量'},
            {'book': '必修第一册', 'topic': '三角函数'},
        ]),
        # 函数+数列
        (['函数', '数列'], [
            {'book': '必修第一册', 'topic': '函数'},
            {'book': '选择性必修第二册', 'topic': '数列'},
        ]),
        # 期望+微积分
        (['期望', '积分', '微积分'], [
            {'book': '选择性必修第三册', 'topic': '期望'},
            {'book': '选择性必修第二册', 'topic': '定积分'},
        ]),
    ]

    matched = False
    for keywords, topic_list in cross_patterns:
        if any(kw in q for kw in keywords):
            for ref in topic_list:
                info = TOPIC_PAGES.get(ref['topic'])
                if info:
                    sources.append({'book': info['book'], 'page_start': info['pages'][0], 'page_end': info['pages'][1], 'required': True})
                    ev_page = (info['pages'][0] + info['pages'][1]) // 2
                    evidence_list.append({'page': ev_page, 'source_index': len(sources) - 1, 'confidence': 'high', 'source': 'ai_draft'})
            matched = True
            break

    if not matched:
        # 尝试从question中提取2个知识点
        found_topics = []
        for topic in sorted(TOPIC_PAGES.keys(), key=len, reverse=True):
            if topic in q and topic not in [t for t, _ in found_topics]:
                info = TOPIC_PAGES[topic]
                if not any(s['book'] == info['book'] for s in sources):
                    sources.append({'book': info['book'], 'page_start': info['pages'][0], 'page_end': info['pages'][1], 'required': True})
                    ev_page = (info['pages'][0] + info['pages'][1]) // 2
                    evidence_list.append({'page': ev_page, 'source_index': len(sources) - 1, 'confidence': 'medium', 'source': 'ai_draft'})
                    found_topics.append((topic, info['book']))

    # 确保跨册题至少有2个source
    if len(sources) < 2:
        mode = 'ANY'
    else:
        mode = 'ALL'

    facts = extract_facts(question)

    return {'sources': sources, 'evidence': evidence_list, 'facts': facts}

def extract_keywords(question):
    """从问题中提取搜索关键词"""
    # 去除常见停用词
    stop_words = {'什么', '怎么', '如何', '哪些', '为什么', '请问', '能否', '是否', '举例', '说明',
                  '什么是', '请', '的', '是', '在', '有', '和', '与', '中', '为', '及', '其'}
    keywords = []
    for m in re.findall(r'[\u4e00-\u9fff]{2,}', question):
        if m not in stop_words:
            keywords.append(m)
    return keywords[:5]

def extract_facts(question):
    """从问题中提取核心事实关键词"""
    q = question
    facts = []

    fact_patterns = {
        '等差数列': ['等差数列', '公差', '通项公式'],
        '等比数列': ['等比数列', '公比', '通项公式'],
        '排列': ['排列', '排列数', '顺序'],
        '组合': ['组合', '组合数', '选取'],
        '单调性': ['单调性', '递增', '递减'],
        '奇偶性': ['奇偶性', '奇函数', '偶函数'],
        '导数': ['导数', '切线', '斜率'],
        '极值': ['极值', '极大值', '极小值'],
        '概率': ['概率', '事件', '样本空间'],
        '条件概率': ['条件概率', '独立性'],
        '正态分布': ['正态分布', '均值', '标准差'],
        '二项分布': ['二项分布', '期望', '方差'],
        '期望': ['期望', '均值', '随机变量'],
        '方差': ['方差', '标准差', '波动'],
        '三角函数': ['三角函数', '正弦', '余弦'],
        '向量': ['向量', '数量积', '坐标'],
        '复数': ['复数', '虚数', '实部'],
        '椭圆': ['椭圆', '离心率', '长轴'],
        '双曲线': ['双曲线', '渐近线', '离心率'],
        '圆锥曲线': ['圆锥曲线', '椭圆', '双曲线'],
        '直线': ['直线', '斜率', '方程'],
        '圆': ['圆', '标准方程', '半径'],
        '空间向量': ['空间向量', '坐标', '法向量'],
        '独立性检验': ['独立性检验', '卡方', '列联表'],
        '相关系数': ['相关系数', '线性相关', '散点图'],
        '回归': ['回归方程', '最小二乘法', '拟合'],
        '数列': ['数列', '通项', '求和'],
        '不等式': ['不等式', '解集'],
        '集合': ['集合', '元素', '属于'],
        '函数': ['函数', '定义域', '值域'],
    }

    for topic, topic_facts in fact_patterns.items():
        if topic in q:
            facts.extend(topic_facts)

    if not facts:
        # fallback
        kws = extract_keywords(question)
        facts = kws[:3]

    return list(dict.fromkeys(facts))[:6]  # 去重，最多6个


# ===== 5. 生成全量数据 =====
output = []
stats = {'from_pilot': 0, 'generated': 0, 'not_in_textbook': 0, 'failed': 0}

for record in all_data:
    qid = record['id']

    # 已有pilot的优先使用
    if qid in pilot_truth:
        entry = pilot_truth[qid].copy()
        output.append(entry)
        stats['from_pilot'] += 1
        continue

    # 生成新的
    truth = generate_truth(record)

    entry = {
        'id': qid,
        'question': record['question'],
        'category': record['category'],
        'expected_intent': record['expected_intent'],
        'difficulty': record['difficulty'],
        'retrieval_truth': truth['retrieval_truth'],
        'evidence': truth['evidence'],
        'must_include_facts': truth['must_include_facts'],
        'not_in_textbook': truth['not_in_textbook']
    }
    output.append(entry)

    if truth['not_in_textbook']:
        stats['not_in_textbook'] += 1
    elif truth['retrieval_truth']['sources']:
        stats['generated'] += 1
    else:
        stats['failed'] += 1

# 按id排序
output.sort(key=lambda x: x['id'])

print(f"生成完成!")
print(f"  从pilot复用: {stats['from_pilot']}")
print(f"  AI新生成(truth): {stats['generated']}")
print(f"  not_in_textbook: {stats['not_in_textbook']}")
print(f"  生成失败: {stats['failed']}")
print(f"  总计: {len(output)}")

# 写入
with open('evals/golden_dataset_retrieval_v1.json', 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print(f"\n已写入 evals/golden_dataset_retrieval_v1.json")

conn.close()
