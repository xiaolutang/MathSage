"""
Golden Dataset 格式和覆盖度验证测试。

验收标准：
  - golden_dataset.json 包含 20+ 条标注数据
  - 每条数据包含：id, question, ground_truth_answer, expected_sources, intent, difficulty
  - 覆盖三种意图：math_concept(5+), math_reasoning(5+), math_image(5+)
  - expected_sources 包含 book 和 page_range 字段
  - 数据格式符合 Ragas 评估输入要求

所有测试均为纯数据格式校验，无外部依赖。
"""

from __future__ import annotations

import json
import os
import sys

import pytest

# 确保 backend 在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Golden Dataset 文件路径（evals 评估数据专用目录）
_DATASET_PATH = os.path.join(
    os.path.dirname(__file__), "..", "evals", "golden_dataset.json"
)

# 合法意图集合
VALID_INTENTS = {"math_concept", "math_reasoning", "math_image"}

# 合法难度集合
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


def _load_dataset() -> list[dict]:
    """加载 golden dataset JSON 文件。"""
    with open(_DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 数据条数测试
# ---------------------------------------------------------------------------


class TestDatasetCount:
    """数据条数验证。"""

    def test_dataset_file_exists(self):
        """golden_dataset.json 文件存在。"""
        assert os.path.isfile(_DATASET_PATH), (
            f"Golden dataset 文件不存在: {_DATASET_PATH}"
        )

    def test_dataset_is_list(self):
        """数据集是 JSON 数组。"""
        data = _load_dataset()
        assert isinstance(data, list), "数据集应为 JSON 数组"

    def test_dataset_count_gte_20(self):
        """验收标准 1：数据条数 >= 20。"""
        data = _load_dataset()
        assert len(data) >= 20, (
            f"数据条数 = {len(data)}, 期望 >= 20"
        )

    def test_dataset_not_empty(self):
        """数据集非空。"""
        data = _load_dataset()
        assert len(data) > 0, "数据集不能为空"


# ---------------------------------------------------------------------------
# 单条数据格式测试
# ---------------------------------------------------------------------------


class TestItemFormat:
    """每条数据格式验证。"""

    @pytest.fixture(scope="class")
    def dataset(self):
        return _load_dataset()

    def test_each_item_has_id(self, dataset):
        """每条数据都有 id 字段。"""
        for item in dataset:
            assert "id" in item, f"缺少 id 字段: {item}"
            assert isinstance(item["id"], str), f"id 应为字符串: {item['id']}"

    def test_each_item_has_question(self, dataset):
        """每条数据都有 question 字段。"""
        for item in dataset:
            assert "question" in item, f"缺少 question 字段: {item.get('id', '?')}"
            assert isinstance(item["question"], str), (
                f"question 应为字符串: {item.get('id', '?')}"
            )
            assert len(item["question"]) > 0, (
                f"question 不能为空: {item.get('id', '?')}"
            )

    def test_each_item_has_ground_truth_answer(self, dataset):
        """每条数据都有 ground_truth_answer 字段。"""
        for item in dataset:
            assert "ground_truth_answer" in item, (
                f"缺少 ground_truth_answer 字段: {item.get('id', '?')}"
            )
            assert isinstance(item["ground_truth_answer"], str), (
                f"ground_truth_answer 应为字符串: {item.get('id', '?')}"
            )
            assert len(item["ground_truth_answer"]) > 0, (
                f"ground_truth_answer 不能为空: {item.get('id', '?')}"
            )

    def test_each_item_has_expected_sources(self, dataset):
        """每条数据都有 expected_sources 字段。"""
        for item in dataset:
            assert "expected_sources" in item, (
                f"缺少 expected_sources 字段: {item.get('id', '?')}"
            )
            sources = item["expected_sources"]
            assert isinstance(sources, list), (
                f"expected_sources 应为数组: {item.get('id', '?')}"
            )
            assert len(sources) > 0, (
                f"expected_sources 不能为空: {item.get('id', '?')}"
            )

    def test_expected_sources_have_book_and_page_range(self, dataset):
        """expected_sources 每项包含 book 和 page_range 字段。"""
        for item in dataset:
            for source in item["expected_sources"]:
                assert "book" in source, (
                    f"expected_sources 缺少 book 字段: {item.get('id', '?')}"
                )
                assert isinstance(source["book"], str), (
                    f"book 应为字符串: {item.get('id', '?')}"
                )
                assert "page_range" in source, (
                    f"expected_sources 缺少 page_range 字段: {item.get('id', '?')}"
                )
                assert isinstance(source["page_range"], list), (
                    f"page_range 应为数组: {item.get('id', '?')}"
                )
                assert len(source["page_range"]) == 2, (
                    f"page_range 应包含 2 个元素 [start, end]: {item.get('id', '?')}"
                )
                start, end = source["page_range"]
                assert isinstance(start, int) and isinstance(end, int), (
                    f"page_range 元素应为整数: {item.get('id', '?')}"
                )
                assert start > 0 and end > 0, (
                    f"page_range 元素应为正整数: {item.get('id', '?')}"
                )
                assert start <= end, (
                    f"page_range 起始页应 <= 结束页: {item.get('id', '?')}"
                )

    def test_each_item_has_intent(self, dataset):
        """每条数据都有 intent 字段。"""
        for item in dataset:
            assert "intent" in item, (
                f"缺少 intent 字段: {item.get('id', '?')}"
            )
            assert item["intent"] in VALID_INTENTS, (
                f"intent '{item['intent']}' 不合法，应为 {VALID_INTENTS}: {item.get('id', '?')}"
            )

    def test_each_item_has_difficulty(self, dataset):
        """每条数据都有 difficulty 字段。"""
        for item in dataset:
            assert "difficulty" in item, (
                f"缺少 difficulty 字段: {item.get('id', '?')}"
            )
            assert item["difficulty"] in VALID_DIFFICULTIES, (
                f"difficulty '{item['difficulty']}' 不合法，应为 {VALID_DIFFICULTIES}: {item.get('id', '?')}"
            )

    def test_ids_are_unique(self, dataset):
        """所有 id 唯一。"""
        ids = [item["id"] for item in dataset]
        assert len(ids) == len(set(ids)), (
            f"存在重复 id: {[iid for iid in ids if ids.count(iid) > 1]}"
        )


# ---------------------------------------------------------------------------
# 意图覆盖度测试
# ---------------------------------------------------------------------------


class TestIntentCoverage:
    """三种意图覆盖度验证。"""

    @pytest.fixture(scope="class")
    def dataset(self):
        return _load_dataset()

    def test_math_concept_gte_5(self, dataset):
        """验收标准 3：math_concept 意图 >= 5 条。"""
        count = sum(1 for item in dataset if item["intent"] == "math_concept")
        assert count >= 5, (
            f"math_concept 条数 = {count}, 期望 >= 5"
        )

    def test_math_reasoning_gte_5(self, dataset):
        """验收标准 3：math_reasoning 意图 >= 5 条。"""
        count = sum(1 for item in dataset if item["intent"] == "math_reasoning")
        assert count >= 5, (
            f"math_reasoning 条数 = {count}, 期望 >= 5"
        )

    def test_math_image_gte_5(self, dataset):
        """验收标准 3：math_image 意图 >= 5 条。"""
        count = sum(1 for item in dataset if item["intent"] == "math_image")
        assert count >= 5, (
            f"math_image 条数 = {count}, 期望 >= 5"
        )

    def test_no_out_of_scope_intent(self, dataset):
        """不包含 out_of_scope 意图（评估数据集只覆盖三种有效意图）。"""
        count = sum(1 for item in dataset if item["intent"] == "out_of_scope")
        assert count == 0, (
            f"评估数据集不应包含 out_of_scope 意图，发现 {count} 条"
        )

    def test_all_valid_intents_covered(self, dataset):
        """三种有效意图全部覆盖。"""
        intents = {item["intent"] for item in dataset}
        assert intents == VALID_INTENTS, (
            f"意图覆盖不完整: {intents}, 期望 {VALID_INTENTS}"
        )


# ---------------------------------------------------------------------------
# Ragas 兼容性测试
# ---------------------------------------------------------------------------


class TestRagasCompatibility:
    """数据格式符合 Ragas 评估输入要求。"""

    @pytest.fixture(scope="class")
    def dataset(self):
        return _load_dataset()

    def test_ragas_required_fields_present(self, dataset):
        """Ragas 必需字段：question, ground_truth。"""
        for item in dataset:
            assert "question" in item, f"缺少 Ragas 必需字段 question: {item.get('id', '?')}"
            assert "ground_truth_answer" in item, (
                f"缺少 Ragas 必需字段 ground_truth_answer (映射为 ground_truth): {item.get('id', '?')}"
            )

    def test_question_not_too_long(self, dataset):
        """问题长度合理（不超过 500 字符）。"""
        for item in dataset:
            assert len(item["question"]) <= 500, (
                f"问题过长 ({len(item['question'])} 字符): {item.get('id', '?')}"
            )

    def test_ground_truth_not_too_short(self, dataset):
        """标准答案有实质内容（不少于 10 字符）。"""
        for item in dataset:
            assert len(item["ground_truth_answer"]) >= 10, (
                f"标准答案过短 ({len(item['ground_truth_answer'])} 字符): {item.get('id', '?')}"
            )

    def test_can_convert_to_ragas_format(self, dataset):
        """可以转换为 Ragas 评估所需的格式。"""
        ragas_data = []
        for item in dataset:
            ragas_item = {
                "question": item["question"],
                "ground_truth": item["ground_truth_answer"],
            }
            ragas_data.append(ragas_item)

        # 验证转换后的数据完整性
        assert len(ragas_data) == len(dataset)
        for r in ragas_data:
            assert "question" in r
            assert "ground_truth" in r
            assert isinstance(r["question"], str)
            assert isinstance(r["ground_truth"], str)


# ---------------------------------------------------------------------------
# 数据质量测试
# ---------------------------------------------------------------------------


class TestDataQuality:
    """数据质量验证。"""

    @pytest.fixture(scope="class")
    def dataset(self):
        return _load_dataset()

    def test_difficulty_distribution(self, dataset):
        """难度分布合理：至少覆盖两种难度级别。"""
        difficulties = {item["difficulty"] for item in dataset}
        assert len(difficulties) >= 2, (
            f"难度级别覆盖不足: {difficulties}, 期望至少覆盖 2 种"
        )

    def test_question_diversity(self, dataset):
        """问题具有多样性：不存在完全相同的问题。"""
        questions = [item["question"] for item in dataset]
        assert len(questions) == len(set(questions)), (
            "存在完全相同的问题，缺乏多样性"
        )

    def test_book_references_valid(self, dataset):
        """教材引用合理：book 字段不为空。"""
        for item in dataset:
            for source in item["expected_sources"]:
                assert len(source["book"].strip()) > 0, (
                    f"book 字段为空: {item.get('id', '?')}"
                )

    def test_page_range_reasonable(self, dataset):
        """页码范围合理：页码在 1-500 之间。"""
        for item in dataset:
            for source in item["expected_sources"]:
                start, end = source["page_range"]
                assert 1 <= start <= 500, (
                    f"起始页码超出合理范围: {start}, id={item.get('id', '?')}"
                )
                assert 1 <= end <= 500, (
                    f"结束页码超出合理范围: {end}, id={item.get('id', '?')}"
                )
