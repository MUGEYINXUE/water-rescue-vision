"""
时序一致性推理模块

针对无人机视频流中单帧检测结果抖动严重、落水者时隐时现的问题，
本模块利用视频帧间时序相关性，对连续帧检测结果进行平滑处理。

核心思想：
    1. 指数移动平均(EMA)平滑：当前帧置信度 = α * 当前帧 + (1-α) * 历史帧
    2. 目标追踪关联：基于IoU匹配将相邻帧检测关联
    3. 消失目标保持：目标短暂消失1-2帧内保持检测，避免闪烁
    4. 支持单帧模式（退化为普通推理）和时序模式

应用场景：
    - 无人机水上救援视频流实时检测
    - 落水者在波浪中时隐时现，需要时序平滑避免漏检
    - 检测框抖动导致视觉体验差，需要时序平滑稳定输出

使用方式：
    在推理循环中，每帧调用update()方法，传入当前帧检测结果，
    返回平滑后的检测结果。模块内部维护历史帧状态。
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


class TrackState:
    """单个目标的追踪状态

    维护每个被追踪目标的历史信息，用于时序平滑。

    Attributes:
        track_id: 追踪ID
        class_id: 类别ID
        box: 当前边界框 [x1, y1, x2, y2]
        confidence: 当前置信度（EMA平滑后）
        raw_confidence: 当前帧原始置信度
        age: 目标存在的帧数
        miss_count: 连续未匹配的帧数
        history_boxes: 历史边界框列表
        history_confs: 历史置信度列表
    """

    def __init__(
        self,
        track_id: int,
        class_id: int,
        box: np.ndarray,
        confidence: float,
    ):
        self.track_id = track_id
        self.class_id = class_id
        self.box = box.copy()
        self.confidence = confidence
        self.raw_confidence = confidence
        self.age = 1
        self.miss_count = 0
        self.history_boxes = [box.copy()]
        self.history_confs = [confidence]


class TemporalEnsemble:
    """时序一致性推理模块

    利用视频帧间时序相关性，平滑检测结果，消除帧间抖动。
    特别适用于无人机水上救援视频流中落水者检测的场景。

    工作流程：
        1. 接收当前帧检测结果
        2. 基于IoU匹配与历史追踪目标关联
        3. 对匹配到的目标进行EMA置信度平滑
        4. 对未匹配的历史目标判断是否保持（消失目标保持）
        5. 对新出现的目标初始化追踪状态
        6. 返回平滑后的检测结果

    Args:
        ema_alpha: EMA平滑系数，默认0.3
                  α越大，越依赖当前帧（响应快但抖动）
                  α越小，越依赖历史帧（平滑但延迟大）
        iou_threshold: IoU匹配阈值，默认0.3
                      低于此阈值的匹配将被拒绝
        keep_frames: 消失目标保持帧数，默认2
                    目标消失后保持的帧数，避免短暂遮挡导致闪烁
        enabled: 是否启用时序平滑，默认True
                False时退化为单帧推理（直接返回输入）

    Example:
        >>> ensemble = TemporalEnsemble(ema_alpha=0.3, iou_threshold=0.3)
        >>> # 模拟3帧检测结果
        >>> det_frame1 = np.array([
        ...     [100, 200, 150, 280, 0.8, 0],  # [x1,y1,x2,y2,conf,cls]
        ...     [300, 100, 400, 250, 0.9, 1],
        ... ])
        >>> det_frame2 = np.array([
        ...     [102, 198, 148, 278, 0.75, 0],  # 同一目标，轻微偏移
        ...     [305, 105, 398, 248, 0.88, 1],
        ... ])
        >>> det_frame3 = np.array([
        ...     [305, 102, 400, 250, 0.85, 1],  # 第一个目标短暂消失
        ... ])
        >>>
        >>> result1 = ensemble.update(det_frame1, frame_id=0)
        >>> result2 = ensemble.update(det_frame2, frame_id=1)
        >>> result3 = ensemble.update(det_frame3, frame_id=2)  # 目标0仍被保持
        >>> print(f"帧3检测数: {len(result3)}")  # 2（消失目标被保持）
        >>> ensemble.reset()  # 重置状态
    """

    def __init__(
        self,
        ema_alpha: float = 0.3,
        iou_threshold: float = 0.3,
        keep_frames: int = 2,
        enabled: bool = True,
    ):
        self.ema_alpha = ema_alpha
        self.iou_threshold = iou_threshold
        self.keep_frames = keep_frames
        self.enabled = enabled

        # 追踪状态
        self._tracks: Dict[int, TrackState] = {}
        self._next_track_id = 0
        self._current_frame_id = -1

    def _compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """计算两个边界框的IoU

        Args:
            box1: 边界框 [x1, y1, x2, y2]
            box2: 边界框 [x1, y1, x2, y2]

        Returns:
            IoU值
        """
        # 交集
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter_area = max(0, x2 - x1) * max(0, y2 - y1)

        # 并集
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = area1 + area2 - inter_area + 1e-7

        return inter_area / union_area

    def _compute_iou_matrix(
        self,
        boxes1: np.ndarray,
        boxes2: np.ndarray,
    ) -> np.ndarray:
        """计算两组边界框的IoU矩阵

        Args:
            boxes1: 边界框数组，形状 (N, 4)
            boxes2: 边界框数组，形状 (M, 4)

        Returns:
            IoU矩阵，形状 (N, M)
        """
        n = len(boxes1)
        m = len(boxes2)
        iou_matrix = np.zeros((n, m), dtype=np.float32)

        for i in range(n):
            for j in range(m):
                iou_matrix[i, j] = self._compute_iou(boxes1[i], boxes2[j])

        return iou_matrix

    def _match_detections(
        self,
        current: np.ndarray,
        previous: Dict[int, TrackState],
    ) -> List[Tuple]:
        """基于IoU匹配当前帧与历史帧的检测

        使用贪心匹配策略：
            1. 计算当前帧检测与所有历史追踪的IoU矩阵
            2. 按IoU从大到小排序
            3. 依次匹配，每个检测和每个追踪只能匹配一次
            4. IoU低于阈值的匹配被拒绝

        Args:
            current: 当前帧检测，形状 (N, 6)，每行 [x1,y1,x2,y2,conf,cls]
            previous: 历史追踪状态字典 {track_id: TrackState}

        Returns:
            匹配对列表 [(current_idx, track_id), ...]
        """
        if len(current) == 0 or len(previous) == 0:
            return []

        # 提取当前帧的边界框
        curr_boxes = current[:, :4]

        # 提取历史追踪的边界框和ID
        prev_ids = list(previous.keys())
        prev_boxes = np.array([previous[tid].box for tid in prev_ids])

        # 计算IoU矩阵
        iou_matrix = self._compute_iou_matrix(curr_boxes, prev_boxes)

        # 贪心匹配
        matches = []
        used_curr = set()
        used_prev = set()

        # 按IoU从大到小排序
        flat_indices = np.argsort(iou_matrix.ravel())[::-1]

        for flat_idx in flat_indices:
            i = flat_idx // len(prev_ids)
            j = flat_idx % len(prev_ids)

            if i in used_curr or j in used_prev:
                continue

            if iou_matrix[i, j] < self.iou_threshold:
                break  # 后续IoU更小，无需继续

            # 类别一致性检查
            curr_cls = int(current[i, 5])
            prev_cls = previous[prev_ids[j]].class_id
            if curr_cls != prev_cls:
                continue

            matches.append((i, prev_ids[j]))
            used_curr.add(i)
            used_prev.add(j)

        return matches

    def _smooth_confidence(
        self,
        current_conf: float,
        matched_history: TrackState,
    ) -> float:
        """时序置信度平滑

        使用指数移动平均(EMA)平滑置信度：
            smoothed = α * current + (1 - α) * history

        α越大，越信任当前帧（响应快但抖动）
        α越小，越信任历史帧（平滑但延迟大）

        Args:
            current_conf: 当前帧原始置信度
            matched_history: 匹配的历史追踪状态

        Returns:
            平滑后的置信度
        """
        smoothed = (
            self.ema_alpha * current_conf
            + (1.0 - self.ema_alpha) * matched_history.confidence
        )
        return float(smoothed)

    def _smooth_box(
        self,
        current_box: np.ndarray,
        matched_history: TrackState,
    ) -> np.ndarray:
        """时序边界框平滑

        使用指数移动平均(EMA)平滑边界框坐标：
            smoothed = α * current + (1 - α) * history

        Args:
            current_box: 当前帧边界框 [x1, y1, x2, y2]
            matched_history: 匹配的历史追踪状态

        Returns:
            平滑后的边界框
        """
        smoothed = (
            self.ema_alpha * current_box
            + (1.0 - self.ema_alpha) * matched_history.box
        )
        return smoothed

    def update(
        self,
        detections: np.ndarray,
        frame_id: int,
    ) -> np.ndarray:
        """更新时序状态并返回平滑后的检测结果

        完整的时序推理流程：
            1. 如果未启用时序模式，直接返回输入
            2. 帧号不连续时重置状态（视频跳转）
            3. 匹配当前帧检测与历史追踪
            4. 更新匹配到的追踪状态（EMA平滑）
            5. 处理未匹配的历史追踪（消失目标保持）
            6. 初始化新出现的追踪
            7. 清理过期的追踪
            8. 返回平滑后的检测结果

        Args:
            detections: 当前帧检测结果，形状 (N, 6)
                       每行 [x1, y1, x2, y2, confidence, class_id]
            frame_id: 当前帧ID

        Returns:
            平滑后的检测结果，形状 (M, 6)
            格式与输入相同 [x1, y1, x2, y2, confidence, class_id]
        """
        # 未启用时序模式，直接返回
        if not self.enabled:
            return detections

        # 帧号不连续（视频跳转），重置状态
        if self._current_frame_id >= 0 and frame_id != self._current_frame_id + 1:
            self.reset()
        self._current_frame_id = frame_id

        # 空检测结果
        if len(detections) == 0:
            # 检查是否有消失目标需要保持
            kept_results = self._keep_missing_targets()
            return kept_results

        # Step 1: 匹配当前帧检测与历史追踪
        matches = self._match_detections(detections, self._tracks)
        matched_curr_indices = set(m[0] for m in matches)
        matched_track_ids = set(m[1] for m in matches)

        # 记录匹配前的追踪ID集合（用于区分新追踪和旧追踪）
        existing_track_ids = set(self._tracks.keys())

        # Step 2: 更新匹配到的追踪状态
        smoothed_results = []
        for curr_idx, track_id in matches:
            det = detections[curr_idx]
            track = self._tracks[track_id]

            # EMA平滑置信度和边界框
            smoothed_conf = self._smooth_confidence(det[4], track)
            smoothed_box = self._smooth_box(det[:4], track)

            # 更新追踪状态
            track.box = smoothed_box
            track.confidence = smoothed_conf
            track.raw_confidence = float(det[4])
            track.age += 1
            track.miss_count = 0
            track.history_boxes.append(smoothed_box.copy())
            track.history_confs.append(smoothed_conf)

            # 保留最近10帧历史
            if len(track.history_boxes) > 10:
                track.history_boxes = track.history_boxes[-10:]
                track.history_confs = track.history_confs[-10:]

            # 添加到结果
            result = np.zeros(6, dtype=np.float32)
            result[:4] = smoothed_box
            result[4] = smoothed_conf
            result[5] = track.class_id
            smoothed_results.append(result)

        # Step 3: 初始化新出现的追踪
        for i in range(len(detections)):
            if i not in matched_curr_indices:
                det = detections[i]
                track_id = self._next_track_id
                self._next_track_id += 1

                new_track = TrackState(
                    track_id=track_id,
                    class_id=int(det[5]),
                    box=det[:4],
                    confidence=float(det[4]),
                )
                self._tracks[track_id] = new_track

                # 新目标直接使用原始检测（无历史可平滑）
                result = det.copy()
                smoothed_results.append(result)

        # Step 4: 处理未匹配的历史追踪（消失目标保持）
        # 注意：只处理匹配前就存在的旧追踪，排除Step 3新添加的追踪
        for track_id in existing_track_ids:
            if track_id not in matched_track_ids:
                track = self._tracks[track_id]
                track.miss_count += 1

                # 消失目标保持：在keep_frames帧内继续输出
                if track.miss_count <= self.keep_frames:
                    # 置信度衰减：每消失一帧，置信度降低10%
                    decay_factor = 1.0 - 0.1 * track.miss_count
                    kept_conf = track.confidence * decay_factor

                    # 使用最后一次匹配的边界框
                    result = np.zeros(6, dtype=np.float32)
                    result[:4] = track.box
                    result[4] = kept_conf
                    result[5] = track.class_id
                    smoothed_results.append(result)

        # Step 5: 清理过期的追踪
        expired_ids = [
            tid for tid, track in self._tracks.items()
            if track.miss_count > self.keep_frames
        ]
        for tid in expired_ids:
            del self._tracks[tid]

        # 拼接结果
        if smoothed_results:
            return np.stack(smoothed_results, axis=0)
        else:
            return np.zeros((0, 6), dtype=np.float32)

    def _keep_missing_targets(self) -> np.ndarray:
        """保持消失目标

        当当前帧无检测结果时，检查历史追踪中是否有需要保持的目标。

        Returns:
            保持的检测结果，形状 (M, 6)
        """
        kept_results = []
        for track_id, track in self._tracks.items():
            track.miss_count += 1
            if track.miss_count <= self.keep_frames:
                decay_factor = 1.0 - 0.1 * track.miss_count
                kept_conf = track.confidence * decay_factor

                result = np.zeros(6, dtype=np.float32)
                result[:4] = track.box
                result[4] = kept_conf
                result[5] = track.class_id
                kept_results.append(result)

        # 清理过期追踪
        expired_ids = [
            tid for tid, track in self._tracks.items()
            if track.miss_count > self.keep_frames
        ]
        for tid in expired_ids:
            del self._tracks[tid]

        if kept_results:
            return np.stack(kept_results, axis=0)
        else:
            return np.zeros((0, 6), dtype=np.float32)

    def reset(self) -> None:
        """重置时序状态

        在以下场景需要重置：
            - 视频切换（帧号不连续）
            - 新的推理任务开始
            - 追踪状态异常

        Example:
            >>> ensemble = TemporalEnsemble()
            >>> # 处理完一个视频后重置
            >>> ensemble.reset()
        """
        self._tracks.clear()
        self._next_track_id = 0
        self._current_frame_id = -1

    def get_track_info(self) -> Dict:
        """获取当前追踪状态信息（用于调试和可视化）

        Returns:
            追踪状态信息字典，包含：
                - num_active_tracks: 活跃追踪数
                - tracks: 各追踪的详细信息
                - frame_id: 当前帧号
        """
        active_tracks = {
            tid: {
                "class_id": track.class_id,
                "confidence": track.confidence,
                "age": track.age,
                "miss_count": track.miss_count,
            }
            for tid, track in self._tracks.items()
            if track.miss_count == 0
        }

        return {
            "num_active_tracks": len(active_tracks),
            "num_total_tracks": len(self._tracks),
            "tracks": active_tracks,
            "frame_id": self._current_frame_id,
        }