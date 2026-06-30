"""
训练回调与Checkpoint管理模块

实现训练过程中的回调机制，包括：
- EarlyStoppingCallback: 早停回调，监控mAP@0.5指标
- CheckpointCallback: 检查点保存回调，定期保存与最优权重管理
- LoggingCallback: 日志记录回调，记录loss/lr/mAP曲线

Checkpoint格式包含：
    model_state_dict, optimizer_state_dict, scheduler_state_dict,
    epoch, best_mAP, metrics, timestamp, config_hash
"""

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


def compute_config_hash(config: Dict) -> str:
    """计算配置字典的哈希值，用于标识训练运行

    Args:
        config: 训练配置字典

    Returns:
        8位十六进制哈希字符串
    """
    config_str = json.dumps(config, sort_keys=True, default=str)
    return hashlib.md5(config_str.encode()).hexdigest()[:8]


class EarlyStoppingCallback:
    """早停回调

    监控指定指标（如mAP@0.5），当指标在patience个epoch内
    未提升超过min_delta时，终止训练。

    Args:
        patience: 容忍的epoch数，默认50
        metric: 监控的指标名称，默认"mAP@0.5"
        min_delta: 最小提升量，默认0.001
        mode: "max"表示指标越大越好，"min"表示越小越好，默认"max"

    Example:
        >>> callback = EarlyStoppingCallback(patience=50, metric="mAP@0.5")
        >>> callback.on_epoch_end(epoch=10, metrics={"mAP@0.5": 0.65})
        >>> should_stop = callback.should_stop
    """

    def __init__(
        self,
        patience: int = 50,
        metric: str = "mAP@0.5",
        min_delta: float = 0.001,
        mode: str = "max",
    ):
        self.patience = patience
        self.metric = metric
        self.min_delta = min_delta
        self.mode = mode

        self.best_value: Optional[float] = None
        self.counter: int = 0
        self.should_stop: bool = False

        logger.info(
            f"[EarlyStopping] patience={patience}, metric={metric}, "
            f"min_delta={min_delta}, mode={mode}"
        )

    def on_epoch_end(self, epoch: int, metrics: Dict[str, float]) -> bool:
        """每个epoch结束时调用

        检查监控指标是否提升，更新早停计数器。

        Args:
            epoch: 当前epoch
            metrics: 当前epoch的指标字典

        Returns:
            是否应该停止训练
        """
        current_value = metrics.get(self.metric)
        if current_value is None:
            logger.warning(
                f"[EarlyStopping] 指标 '{self.metric}' 不存在于metrics中，跳过早停检查"
            )
            return False

        if self.best_value is None:
            self.best_value = current_value
            self.counter = 0
            return False

        # 判断是否提升
        improved = False
        if self.mode == "max":
            improved = current_value > self.best_value + self.min_delta
        elif self.mode == "min":
            improved = current_value < self.best_value - self.min_delta

        if improved:
            self.best_value = current_value
            self.counter = 0
            logger.info(
                f"[EarlyStopping] {self.metric} 提升至 {current_value:.4f}, "
                f"重置计数器"
            )
        else:
            self.counter += 1
            logger.info(
                f"[EarlyStopping] {self.metric} 未提升 "
                f"({self.counter}/{self.patience}), "
                f"当前={current_value:.4f}, 最优={self.best_value:.4f}"
            )

        if self.counter >= self.patience:
            self.should_stop = True
            logger.info(
                f"[EarlyStopping] 触发早停！{self.metric} 在 {self.patience} "
                f"个epoch内未提升超过 {self.min_delta}"
            )

        return self.should_stop

    def state_dict(self) -> Dict:
        """获取早停状态字典"""
        return {
            "best_value": self.best_value,
            "counter": self.counter,
            "should_stop": self.should_stop,
            "patience": self.patience,
            "metric": self.metric,
            "min_delta": self.min_delta,
            "mode": self.mode,
        }

    def load_state_dict(self, state_dict: Dict) -> None:
        """加载早停状态字典

        Args:
            state_dict: 早停状态字典
        """
        self.best_value = state_dict.get("best_value")
        self.counter = state_dict.get("counter", 0)
        self.should_stop = state_dict.get("should_stop", False)


class CheckpointCallback:
    """检查点保存回调

    每save_period个epoch保存一次checkpoint，当监控指标提升时
    更新best权重文件。best权重文件不会被覆盖已有文件（使用
    时间戳后缀确保安全）。

    Checkpoint包含：
        - model_state_dict: 模型权重
        - optimizer_state_dict: 优化器状态
        - scheduler_state_dict: 调度器状态
        - epoch: 当前epoch
        - best_mAP: 最优mAP值
        - metrics: 当前epoch的指标
        - timestamp: 保存时间戳
        - config_hash: 配置哈希

    Args:
        save_dir: 保存目录，默认"runs/train"
        save_period: 保存间隔（epoch数），默认10
        monitor: 监控指标名称，默认"mAP@0.5"
        save_best: 是否保存最优权重，默认True
        mode: "max"或"min"，默认"max"

    Example:
        >>> callback = CheckpointCallback(save_dir="runs/exp1", save_period=10)
        >>> callback.on_epoch_end(
        ...     epoch=20, metrics={"mAP@0.5": 0.72},
        ...     model=model, optimizer=optimizer, scheduler=scheduler,
        ...     config_hash="abc12345"
        ... )
    """

    def __init__(
        self,
        save_dir: str = "runs/train",
        save_period: int = 10,
        monitor: str = "mAP@0.5",
        save_best: bool = True,
        mode: str = "max",
    ):
        self.save_dir = Path(save_dir)
        self.save_period = save_period
        self.monitor = monitor
        self.save_best = save_best
        self.mode = mode

        self.best_value: Optional[float] = None
        self.best_checkpoint_path: Optional[str] = None

        # 创建保存目录
        self.save_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"[Checkpoint] save_dir={save_dir}, save_period={save_period}, "
            f"monitor={monitor}, save_best={save_best}"
        )

    def _is_improved(self, current: float) -> bool:
        """判断当前值是否优于历史最优

        Args:
            current: 当前指标值

        Returns:
            是否提升
        """
        if self.best_value is None:
            return True
        if self.mode == "max":
            return current > self.best_value
        else:
            return current < self.best_value

    def _build_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, float],
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        config_hash: str = "",
        extra_state: Optional[Dict] = None,
    ) -> Dict:
        """构建checkpoint字典

        Args:
            epoch: 当前epoch
            metrics: 指标字典
            model: 模型
            optimizer: 优化器
            scheduler: 学习率调度器
            config_hash: 配置哈希
            extra_state: 额外状态信息

        Returns:
            checkpoint字典
        """
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_mAP": self.best_value,
            "metrics": metrics,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config_hash": config_hash,
        }
        if extra_state is not None:
            checkpoint["extra_state"] = extra_state
        return checkpoint

    def _save_checkpoint(self, checkpoint: Dict, filepath: Path) -> None:
        """保存checkpoint到文件

        Args:
            checkpoint: checkpoint字典
            filepath: 保存路径
        """
        torch.save(checkpoint, str(filepath))
        logger.info(f"[Checkpoint] 已保存: {filepath}")

    def on_epoch_end(
        self,
        epoch: int,
        metrics: Dict[str, float],
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        config_hash: str = "",
        extra_state: Optional[Dict] = None,
    ) -> Optional[str]:
        """每个epoch结束时调用

        根据save_period定期保存checkpoint，当监控指标提升时保存best权重。

        注意：best权重文件不会被覆盖。当新的best出现时，会创建
        新的best文件，旧文件保留不变。

        Args:
            epoch: 当前epoch
            metrics: 当前epoch的指标字典
            model: 模型
            optimizer: 优化器
            scheduler: 学习率调度器
            config_hash: 配置哈希
            extra_state: 额外状态信息（如早停状态等）

        Returns:
            保存的best checkpoint路径，若未保存best则返回None
        """
        saved_best_path = None
        current_value = metrics.get(self.monitor)

        # --- 定期保存 ---
        if (epoch + 1) % self.save_period == 0:
            checkpoint = self._build_checkpoint(
                epoch=epoch,
                metrics=metrics,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config_hash=config_hash,
                extra_state=extra_state,
            )
            filepath = self.save_dir / f"checkpoint_epoch_{epoch + 1}.pt"
            self._save_checkpoint(checkpoint, filepath)

        # --- 保存best权重 ---
        if self.save_best and current_value is not None and self._is_improved(current_value):
            self.best_value = current_value
            checkpoint = self._build_checkpoint(
                epoch=epoch,
                metrics=metrics,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config_hash=config_hash,
                extra_state=extra_state,
            )

            # 使用时间戳后缀确保不覆盖已有best权重
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            best_filename = f"best_mAP{current_value:.4f}_{timestamp}.pt"
            best_filepath = self.save_dir / best_filename

            self._save_checkpoint(checkpoint, best_filepath)
            self.best_checkpoint_path = str(best_filepath)
            saved_best_path = str(best_filepath)

            # 同时保存一个latest best的软链接/副本（方便加载）
            latest_best_path = self.save_dir / "best_latest.pt"
            self._save_checkpoint(checkpoint, latest_best_path)

            logger.info(
                f"[Checkpoint] 新的best {self.monitor}={current_value:.4f}, "
                f"保存至 {best_filepath}"
            )

        return saved_best_path

    def state_dict(self) -> Dict:
        """获取回调状态字典"""
        return {
            "best_value": self.best_value,
            "best_checkpoint_path": self.best_checkpoint_path,
        }

    def load_state_dict(self, state_dict: Dict) -> None:
        """加载回调状态字典

        Args:
            state_dict: 回调状态字典
        """
        self.best_value = state_dict.get("best_value")
        self.best_checkpoint_path = state_dict.get("best_checkpoint_path")


class LoggingCallback:
    """日志记录回调

    记录训练过程中的loss、学习率、mAP等指标，
    支持TensorBoard和终端输出。

    Args:
        log_dir: TensorBoard日志目录，默认"runs/logs"
        use_tensorboard: 是否使用TensorBoard，默认True
        print_freq: 终端打印频率（batch数），默认50

    Example:
        >>> callback = LoggingCallback(log_dir="runs/logs", print_freq=50)
        >>> callback.on_train_start(config={"lr": 0.001, "epochs": 300})
        >>> callback.on_batch_end(epoch=0, batch_idx=10, loss=2.5, lr=0.0005)
        >>> callback.on_epoch_end(epoch=0, metrics={"mAP@0.5": 0.45})
    """

    def __init__(
        self,
        log_dir: str = "runs/logs",
        use_tensorboard: bool = True,
        print_freq: int = 50,
    ):
        self.log_dir = Path(log_dir)
        self.use_tensorboard = use_tensorboard
        self.print_freq = print_freq

        self.writer = None
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "lr": [],
            "mAP@0.5": [],
            "mAP@0.5:0.95": [],
        }

        # 创建日志目录
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # 初始化TensorBoard
        if self.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=str(self.log_dir))
                logger.info(f"[Logging] TensorBoard日志目录: {self.log_dir}")
            except ImportError:
                logger.warning(
                    "[Logging] tensorboard未安装，将仅使用终端日志。"
                    "安装方法: pip install tensorboard"
                )
                self.use_tensorboard = False

    def on_train_start(self, config: Dict) -> None:
        """训练开始时调用

        Args:
            config: 训练配置字典
        """
        logger.info("[Logging] 训练开始")
        logger.info(f"[Logging] 配置: {json.dumps(config, indent=2, default=str)}")

        if self.writer is not None:
            # 记录超参数
            hparams = {}
            for key, value in config.items():
                if isinstance(value, (int, float, str, bool)):
                    hparams[key] = value
                elif isinstance(value, (list, dict)):
                    hparams[key] = str(value)
            self.writer.add_hparams(hparams, {})

    def on_batch_end(
        self,
        epoch: int,
        batch_idx: int,
        loss: float,
        lr: float,
        loss_components: Optional[Dict[str, float]] = None,
    ) -> None:
        """每个batch结束时调用

        Args:
            epoch: 当前epoch
            batch_idx: 当前batch索引
            loss: 总损失
            lr: 当前学习率
            loss_components: 损失分量字典
        """
        global_step = epoch * 1000 + batch_idx  # 估计的global step

        if self.writer is not None:
            self.writer.add_scalar("train/batch_loss", loss, global_step)
            self.writer.add_scalar("train/lr", lr, global_step)

            if loss_components is not None:
                for name, value in loss_components.items():
                    self.writer.add_scalar(f"train/{name}", value, global_step)

        # 终端打印
        if (batch_idx + 1) % self.print_freq == 0:
            msg = (
                f"Epoch [{epoch}] Batch [{batch_idx + 1}] "
                f"Loss: {loss:.4f} LR: {lr:.6f}"
            )
            if loss_components:
                comp_str = " ".join(
                    f"{k}: {v:.4f}" for k, v in loss_components.items()
                )
                msg += f" | {comp_str}"
            logger.info(msg)

    def on_epoch_end(
        self,
        epoch: int,
        metrics: Dict[str, float],
        train_loss: Optional[float] = None,
        val_loss: Optional[float] = None,
        lr: Optional[float] = None,
    ) -> None:
        """每个epoch结束时调用

        Args:
            epoch: 当前epoch
            metrics: 验证指标字典
            train_loss: 训练损失
            val_loss: 验证损失
            lr: 当前学习率
        """
        # 记录到历史
        if train_loss is not None:
            self.history["train_loss"].append(train_loss)
        if val_loss is not None:
            self.history["val_loss"].append(val_loss)
        if lr is not None:
            self.history["lr"].append(lr)

        map_50 = metrics.get("mAP@0.5")
        map_50_95 = metrics.get("mAP@0.5:0.95")
        if map_50 is not None:
            self.history["mAP@0.5"].append(map_50)
        if map_50_95 is not None:
            self.history["mAP@0.5:0.95"].append(map_50_95)

        # TensorBoard记录
        if self.writer is not None:
            if train_loss is not None:
                self.writer.add_scalar("train/epoch_loss", train_loss, epoch)
            if val_loss is not None:
                self.writer.add_scalar("val/epoch_loss", val_loss, epoch)
            if lr is not None:
                self.writer.add_scalar("train/epoch_lr", lr, epoch)

            for metric_name, metric_value in metrics.items():
                self.writer.add_scalar(f"val/{metric_name}", metric_value, epoch)

        # 终端打印
        msg = f"Epoch [{epoch}] "
        if train_loss is not None:
            msg += f"Train Loss: {train_loss:.4f} "
        if val_loss is not None:
            msg += f"Val Loss: {val_loss:.4f} "
        if lr is not None:
            msg += f"LR: {lr:.6f} "
        if map_50 is not None:
            msg += f"mAP@0.5: {map_50:.4f} "
        if map_50_95 is not None:
            msg += f"mAP@0.5:0.95: {map_50_95:.4f}"

        logger.info(msg)

        # 打印各类别P/R/F1
        class_names = ["person", "boat", "buoy"]
        for cls_name in class_names:
            p_val = metrics.get(f"{cls_name}/precision")
            r_val = metrics.get(f"{cls_name}/recall")
            f1_val = metrics.get(f"{cls_name}/f1")
            if p_val is not None or r_val is not None or f1_val is not None:
                cls_msg = f"  {cls_name}: "
                if p_val is not None:
                    cls_msg += f"P={p_val:.4f} "
                if r_val is not None:
                    cls_msg += f"R={r_val:.4f} "
                if f1_val is not None:
                    cls_msg += f"F1={f1_val:.4f}"
                logger.info(cls_msg)

    def on_train_end(self) -> None:
        """训练结束时调用"""
        logger.info("[Logging] 训练结束")

        # 保存训练历史到JSON
        history_path = self.log_dir / "training_history.json"
        with open(str(history_path), "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        logger.info(f"[Logging] 训练历史已保存至 {history_path}")

        # 关闭TensorBoard
        if self.writer is not None:
            self.writer.close()

    def get_history(self) -> Dict[str, List[float]]:
        """获取训练历史

        Returns:
            训练历史字典，包含loss/lr/mAP曲线数据
        """
        return self.history.copy()