"""
自适应锚框生成模块

针对水上救援场景目标尺度变化极大的问题（远处落水者极小，近处船只极大），
固定锚框难以适应，本模块基于k-means++聚类+遗传算法，从训练集标注中
自动学习最优锚框尺寸。

核心流程：
    1. 从训练集标注中提取所有目标的宽高
    2. k-means++聚类生成初始锚框（以IoU距离为度量）
    3. 遗传算法微调锚框（以平均IoU为适应度函数）
    4. 评估锚框质量（平均IoU、覆盖率）
    5. 与默认COCO锚框对比，展示自适应锚框的优越性

创新点：
    - IoU距离度量：相比欧氏距离，IoU距离更贴合检测任务
    - k-means++初始化：避免随机初始化导致的局部最优
    - 遗传算法微调：在聚类基础上进一步优化锚框
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


# COCO默认锚框（用于对比）
COCO_ANCHORS = np.array([
    [10, 13], [16, 30], [33, 23],       # P3/8
    [30, 61], [62, 45], [59, 119],       # P4/16
    [116, 90], [156, 198], [373, 326],   # P5/32
], dtype=np.float32)


class AutoAnchor:
    """自适应锚框生成器

    基于k-means++聚类+遗传算法，从训练集标注中自动学习最优锚框。
    针对水上救援场景目标尺度变化极大的问题，自适应锚框能显著提升
    小目标（远处落水者）和大目标（近处船只）的检测精度。

    Args:
        num_anchors: 锚框数量，默认9（3个尺度×3个锚框）
        img_size: 输入图像尺寸，默认640
        iou_threshold: 遗传算法中IoU阈值，默认0.25
        verbose: 是否打印详细信息，默认True

    Example:
        >>> # 从标注数据生成自适应锚框
        >>> auto_anchor = AutoAnchor(num_anchors=9, img_size=640)
        >>> # dataset为标注数据，每个元素为 (width, height) 的numpy数组
        >>> annotations = np.random.rand(1000, 2) * 300  # 模拟标注
        >>> anchors = auto_anchor.auto_anchor(annotations)
        >>> print(f"自适应锚框: {anchors}")
        >>> # 评估锚框质量
        >>> metrics = auto_anchor.evaluate_anchors(anchors, annotations)
        >>> print(f"平均IoU: {metrics['avg_iou']:.4f}")
    """

    def __init__(
        self,
        num_anchors: int = 9,
        img_size: int = 640,
        iou_threshold: float = 0.25,
        verbose: bool = True,
    ):
        self.num_anchors = num_anchors
        self.img_size = img_size
        self.iou_threshold = iou_threshold
        self.verbose = verbose

    def _iou_distance(self, boxes: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        """计算IoU距离矩阵

        使用1-IoU作为距离度量，比欧氏距离更贴合检测任务。
        IoU距离衡量了锚框与真实框的重叠程度。

        Args:
            boxes: 真实框宽高，形状 (N, 2)，每行 [w, h]
            anchors: 锚框宽高，形状 (M, 2)，每行 [w, h]

        Returns:
            IoU距离矩阵，形状 (N, M)，值域 [0, 1]
        """
        # 计算交集面积
        min_w = np.minimum(boxes[:, 0:1], anchors[:, 0])  # (N, M)
        min_h = np.minimum(boxes[:, 1:2], anchors[:, 1])  # (N, M)
        inter_area = min_w * min_h  # (N, M)

        # 计算并集面积
        boxes_area = boxes[:, 0:1] * boxes[:, 1:2]  # (N, 1)
        anchors_area = anchors[:, 0] * anchors[:, 1]  # (M,)
        union_area = boxes_area + anchors_area - inter_area  # (N, M)

        # IoU距离 = 1 - IoU
        iou = inter_area / (union_area + 1e-7)
        return 1.0 - iou

    def _avg_iou(self, boxes: np.ndarray, anchors: np.ndarray) -> float:
        """计算平均IoU

        对每个真实框，找到IoU最大的锚框，取平均。

        Args:
            boxes: 真实框宽高，形状 (N, 2)
            anchors: 锚框宽高，形状 (M, 2)

        Returns:
            平均IoU值
        """
        iou_dist = self._iou_distance(boxes, anchors)  # (N, M)
        iou_matrix = 1.0 - iou_dist  # (N, M)
        max_iou_per_box = iou_matrix.max(axis=1)  # (N,)
        return float(max_iou_per_box.mean())

    def kmeans_anchors(
        self,
        dataset: np.ndarray,
        n_iter: int = 1000,
    ) -> np.ndarray:
        """k-means++聚类生成锚框

        使用IoU距离作为度量，k-means++初始化避免局部最优。
        相比标准k-means，k-means++通过概率化选择初始中心，
        使初始中心尽可能分散，提升聚类质量。

        Args:
            dataset: 真实框宽高数据，形状 (N, 2)，每行 [w, h]
            n_iter: 最大迭代次数，默认1000

        Returns:
            聚类得到的锚框，形状 (num_anchors, 2)，每行 [w, h]
        """
        n = len(dataset)
        if n < self.num_anchors:
            if self.verbose:
                print(f"[AutoAnchor] 警告: 样本数({n})少于锚框数({self.num_anchors})，"
                      f"将使用所有样本作为锚框")
            return dataset.copy()

        # === k-means++ 初始化 ===
        # 第一个中心随机选择
        centers = np.zeros((self.num_anchors, 2), dtype=np.float32)
        first_idx = np.random.randint(0, n)
        centers[0] = dataset[first_idx]

        # 后续中心按概率选择（距离越远概率越大）
        for i in range(1, self.num_anchors):
            # 计算每个样本到最近中心的距离
            dist = self._iou_distance(dataset, centers[:i])  # (N, i)
            min_dist = dist.min(axis=1)  # (N,)

            # 按距离的平方作为概率选择下一个中心
            prob = min_dist ** 2
            prob /= prob.sum() + 1e-7
            next_idx = np.random.choice(n, p=prob)
            centers[i] = dataset[next_idx]

        if self.verbose:
            print(f"[AutoAnchor] k-means++初始化完成，开始迭代...")

        # === k-means 迭代 ===
        labels = np.zeros(n, dtype=np.int32)
        for iteration in range(n_iter):
            # 分配：每个样本分配到最近的中心
            dist = self._iou_distance(dataset, centers)  # (N, num_anchors)
            new_labels = dist.argmin(axis=1)  # (N,)

            # 更新：每个簇的中心取中位数（比均值更鲁棒）
            new_centers = np.zeros_like(centers)
            for k in range(self.num_anchors):
                cluster_points = dataset[new_labels == k]
                if len(cluster_points) > 0:
                    new_centers[k] = np.median(cluster_points, axis=0)
                else:
                    # 空簇：随机重新初始化
                    new_centers[k] = dataset[np.random.randint(0, n)]

            # 收敛判断
            shift = np.abs(new_centers - centers).max()
            centers = new_centers
            labels = new_labels

            if shift < 1e-6:
                if self.verbose:
                    print(f"[AutoAnchor] k-means在第{iteration + 1}轮收敛")
                break

        # 按面积排序锚框（小→大）
        areas = centers[:, 0] * centers[:, 1]
        sorted_indices = np.argsort(areas)
        anchors = centers[sorted_indices]

        if self.verbose:
            avg_iou = self._avg_iou(dataset, anchors)
            print(f"[AutoAnchor] k-means聚类完成，平均IoU: {avg_iou:.4f}")
            print(f"[AutoAnchor] 聚类锚框: {anchors.tolist()}")

        return anchors

    def genetic_evolve(
        self,
        anchors: np.ndarray,
        dataset: np.ndarray,
        generations: int = 1000,
        population_size: int = 50,
        mutation_prob: float = 0.1,
        mutation_range: float = 0.2,
    ) -> np.ndarray:
        """遗传算法微调锚框

        在k-means聚类结果基础上，使用遗传算法进一步优化锚框。
        以平均IoU为适应度函数，通过选择、交叉、变异操作搜索更优锚框。

        遗传算法参数说明：
            - 种群大小: 每代50个个体（每个个体为一组锚框）
            - 变异概率: 10%的锚框维度发生变异
            - 变异范围: 在原值±20%范围内随机变异
            - 精英保留: 最优个体直接进入下一代

        Args:
            anchors: 初始锚框（通常来自k-means），形状 (num_anchors, 2)
            dataset: 真实框宽高数据，形状 (N, 2)
            generations: 遗传代数，默认1000
            population_size: 种群大小，默认50
            mutation_prob: 变异概率，默认0.1
            mutation_range: 变异范围（相对值），默认0.2

        Returns:
            优化后的锚框，形状 (num_anchors, 2)
        """
        if self.verbose:
            print(f"[AutoAnchor] 开始遗传算法微调，种群={population_size}，"
                  f"代数={generations}")

        # 初始化种群：在初始锚框基础上添加随机扰动
        population = np.zeros((population_size, self.num_anchors, 2), dtype=np.float32)
        for i in range(population_size):
            noise = np.random.randn(self.num_anchors, 2).astype(np.float32) * 0.1
            population[i] = anchors * (1.0 + noise)
            population[i] = np.clip(population[i], 1.0, self.img_size)

        # 计算初始适应度
        fitness = np.array([
            self._avg_iou(dataset, ind) for ind in population
        ])

        best_idx = fitness.argmax()
        best_fitness = fitness[best_idx]
        best_individual = population[best_idx].copy()

        for gen in range(generations):
            # 选择：轮盘赌选择（适应度越高被选中概率越大）
            fitness_shifted = fitness - fitness.min() + 1e-7
            prob = fitness_shifted / fitness_shifted.sum()
            selected_indices = np.random.choice(
                population_size, size=population_size, p=prob
            )

            new_population = np.zeros_like(population)

            # 精英保留：最优个体直接进入下一代
            new_population[0] = best_individual.copy()

            # 交叉和变异
            for i in range(1, population_size):
                # 随机选择两个父代
                parent1 = population[selected_indices[i]]
                parent2_idx = np.random.randint(0, population_size)
                parent2 = population[parent2_idx]

                # 交叉：随机选择每个锚框来自父代1或父代2
                crossover_mask = np.random.rand(self.num_anchors) > 0.5
                child = np.where(
                    crossover_mask[:, np.newaxis],
                    parent1,
                    parent2,
                )

                # 变异：随机扰动部分锚框
                mutation_mask = np.random.rand(self.num_anchors, 2) < mutation_prob
                mutation = np.random.randn(self.num_anchors, 2).astype(np.float32)
                mutation *= mutation_range
                child = child * (1.0 + mutation * mutation_mask)
                child = np.clip(child, 1.0, self.img_size)

                new_population[i] = child

            population = new_population

            # 计算新一代适应度
            fitness = np.array([
                self._avg_iou(dataset, ind) for ind in population
            ])

            # 更新全局最优
            gen_best_idx = fitness.argmax()
            if fitness[gen_best_idx] > best_fitness:
                best_fitness = fitness[gen_best_idx]
                best_individual = population[gen_best_idx].copy()

            # 定期打印进度
            if self.verbose and (gen + 1) % 200 == 0:
                print(f"[AutoAnchor] 遗传算法第{gen + 1}代，"
                      f"最优IoU: {best_fitness:.4f}")

        if self.verbose:
            print(f"[AutoAnchor] 遗传算法完成，最优IoU: {best_fitness:.4f}")
            print(f"[AutoAnchor] 优化锚框: {best_individual.tolist()}")

        # 按面积排序
        areas = best_individual[:, 0] * best_individual[:, 1]
        sorted_indices = np.argsort(areas)
        return best_individual[sorted_indices]

    def evaluate_anchors(
        self,
        anchors: np.ndarray,
        dataset: np.ndarray,
    ) -> Dict:
        """评估锚框质量

        从多个维度评估锚框质量：
            1. 平均IoU：每个真实框与最佳匹配锚框的IoU均值
            2. 覆盖率：IoU超过阈值(0.5)的真实框比例
            3. 各尺度IoU：P3/P4/P5三个尺度分别的IoU
            4. 与COCO锚框对比：展示自适应锚框的优越性

        Args:
            anchors: 待评估锚框，形状 (num_anchors, 2)
            dataset: 真实框宽高数据，形状 (N, 2)

        Returns:
            评估结果字典，包含：
                - avg_iou: 平均IoU
                - coverage: 覆盖率（IoU>0.5的比例）
                - per_scale_iou: 各尺度IoU
                - coco_avg_iou: COCO锚框的平均IoU
                - improvement_vs_coco: 相比COCO锚框的IoU提升
        """
        # 整体平均IoU
        avg_iou = self._avg_iou(dataset, anchors)

        # 覆盖率
        iou_dist = self._iou_distance(dataset, anchors)
        iou_matrix = 1.0 - iou_dist
        max_iou_per_box = iou_matrix.max(axis=1)
        coverage = float((max_iou_per_box > 0.5).mean())

        # 各尺度IoU（假设前3个为P3，中间3个为P4，后3个为P5）
        per_scale_iou = {}
        if self.num_anchors == 9:
            scale_names = ["P3", "P4", "P5"]
            anchors_per_scale = self.num_anchors // 3

            # 按目标面积划分数据集
            box_areas = dataset[:, 0] * dataset[:, 1]
            area_thresholds = np.percentile(box_areas, [33, 67])

            small_mask = box_areas <= area_thresholds[0]
            medium_mask = (box_areas > area_thresholds[0]) & (box_areas <= area_thresholds[1])
            large_mask = box_areas > area_thresholds[1]

            scale_data = [
                ("P3_small", dataset[small_mask], anchors[:anchors_per_scale]),
                ("P4_medium", dataset[medium_mask],
                 anchors[anchors_per_scale:2 * anchors_per_scale]),
                ("P5_large", dataset[large_mask],
                 anchors[2 * anchors_per_scale:]),
            ]

            for name, data, scale_anchors in scale_data:
                if len(data) > 0:
                    per_scale_iou[name] = self._avg_iou(data, scale_anchors)
                else:
                    per_scale_iou[name] = 0.0

        # 与COCO锚框对比
        coco_avg_iou = self._avg_iou(dataset, COCO_ANCHORS)
        improvement_vs_coco = avg_iou - coco_avg_iou

        result = {
            "avg_iou": avg_iou,
            "coverage": coverage,
            "per_scale_iou": per_scale_iou,
            "coco_avg_iou": coco_avg_iou,
            "improvement_vs_coco": improvement_vs_coco,
        }

        if self.verbose:
            print(f"[AutoAnchor] ===== 锚框评估结果 =====")
            print(f"  平均IoU: {avg_iou:.4f}")
            print(f"  覆盖率(IoU>0.5): {coverage:.4f}")
            if per_scale_iou:
                for k, v in per_scale_iou.items():
                    print(f"  {k} IoU: {v:.4f}")
            print(f"  COCO锚框平均IoU: {coco_avg_iou:.4f}")
            print(f"  相比COCO提升: {improvement_vs_coco:+.4f}")

        return result

    def auto_anchor(
        self,
        dataset: np.ndarray,
        kmeans_iter: int = 1000,
        ga_generations: int = 1000,
    ) -> np.ndarray:
        """一键生成自适应锚框

        完整的自适应锚框生成流程：
            1. k-means++聚类生成初始锚框
            2. 遗传算法微调锚框
            3. 评估锚框质量
            4. 返回最优锚框

        Args:
            dataset: 真实框宽高数据，形状 (N, 2)，每行 [w, h]
                     宽高需基于img_size的像素坐标
            kmeans_iter: k-means最大迭代次数，默认1000
            ga_generations: 遗传算法代数，默认1000

        Returns:
            自适应锚框，形状 (num_anchors, 2)，每行 [w, h]
                     已按面积从小到大排序
        """
        if self.verbose:
            print(f"[AutoAnchor] ===== 开始自适应锚框生成 =====")
            print(f"  数据集大小: {len(dataset)}")
            print(f"  锚框数量: {self.num_anchors}")
            print(f"  图像尺寸: {self.img_size}")

        # 数据预处理：过滤异常值
        valid_mask = (dataset[:, 0] > 0) & (dataset[:, 1] > 0)
        valid_mask &= (dataset[:, 0] < self.img_size) & (dataset[:, 1] < self.img_size)
        clean_dataset = dataset[valid_mask]

        if len(clean_dataset) < self.num_anchors:
            if self.verbose:
                print(f"[AutoAnchor] 警告: 有效样本数({len(clean_dataset)})不足，"
                      f"使用COCO默认锚框")
            return COCO_ANCHORS.copy()

        # Step 1: k-means++聚类
        if self.verbose:
            print(f"\n[AutoAnchor] Step 1: k-means++聚类")
        initial_anchors = self.kmeans_anchors(clean_dataset, n_iter=kmeans_iter)

        # Step 2: 遗传算法微调
        if self.verbose:
            print(f"\n[AutoAnchor] Step 2: 遗传算法微调")
        optimized_anchors = self.genetic_evolve(
            initial_anchors, clean_dataset, generations=ga_generations
        )

        # Step 3: 评估锚框质量
        if self.verbose:
            print(f"\n[AutoAnchor] Step 3: 评估锚框质量")
        metrics = self.evaluate_anchors(optimized_anchors, clean_dataset)

        if self.verbose:
            print(f"\n[AutoAnchor] ===== 自适应锚框生成完成 =====")
            print(f"  最终锚框: {optimized_anchors.tolist()}")
            print(f"  最终平均IoU: {metrics['avg_iou']:.4f}")
            print(f"  相比COCO提升: {metrics['improvement_vs_coco']:+.4f}")

        return optimized_anchors

    @staticmethod
    def load_annotations_from_dataset(
        annotation_path: str,
        img_size: int = 640,
    ) -> np.ndarray:
        """从标注文件加载目标宽高

        支持YOLO格式标注文件（每行: class x_center y_center width height）。

        Args:
            annotation_path: 标注文件路径或目录路径
            img_size: 图像尺寸，用于将归一化坐标转换为像素坐标

        Returns:
            目标宽高数组，形状 (N, 2)，每行 [w, h]（像素坐标）

        Example:
            >>> widths_heights = AutoAnchor.load_annotations_from_dataset(
            ...     "datasets/water_rescue/labels/train/"
            ... )
            >>> print(f"加载了 {len(widths_heights)} 个标注")
        """
        import os
        import glob

        all_wh = []

        # 支持单文件或目录
        if os.path.isdir(annotation_path):
            label_files = glob.glob(
                os.path.join(annotation_path, "**", "*.txt"),
                recursive=True,
            )
        else:
            label_files = [annotation_path]

        for label_file in label_files:
            try:
                with open(label_file, "r") as f:
                    lines = f.readlines()

                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        # YOLO格式: class x_center y_center width height
                        w_norm = float(parts[3])
                        h_norm = float(parts[4])
                        # 转换为像素坐标
                        w_pixel = w_norm * img_size
                        h_pixel = h_norm * img_size
                        all_wh.append([w_pixel, h_pixel])
            except Exception:
                continue

        if len(all_wh) == 0:
            return np.zeros((0, 2), dtype=np.float32)

        return np.array(all_wh, dtype=np.float32)