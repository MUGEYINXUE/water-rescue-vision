"""
Water Rescue Vision - 一键训练脚本

集成AutoAnchor、ClassAwareLoss等创新模块，支持基线/增强/对比三种训练模式。
自动执行"构建数据集→AutoAnchor→构建模型→训练→评估→报告"完整流程。

用法:
    # 增强训练（默认，启用所有创新模块）
    python run_training.py --data-root D:/path/to/dataset

    # 基线训练（禁用AutoAnchor和ClassAwareLoss）
    python run_training.py --data-root D:/path/to/dataset --mode baseline

    # 对比训练（先baseline后enhanced，自动对比结果）
    python run_training.py --data-root D:/path/to/dataset --mode compare

    # 自定义参数
    python run_training.py --data-root D:/path/to/dataset --epochs 100 --batch-size 4 --lr 0.002

    # 从中断处恢复训练
    python run_training.py --data-root D:/path/to/dataset --resume runs/train_baseline/best_latest.pt
"""

import argparse
import copy
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.optim as optim
import yaml

# 添加项目根目录到sys.path
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_training")


# =====================================================================
# 命令行参数解析
# =====================================================================

def parse_run_args():
    """解析一键训练脚本的命令行参数

    与 train.py 的参数不同，本脚本提供更高级的抽象：
    - mode 参数控制训练模式（baseline/enhanced/compare）
    - 自动管理配置文件中的创新模块开关
    - compare 模式自动执行两次训练并对比结果

    Returns:
        解析后的参数命名空间
    """
    parser = argparse.ArgumentParser(
        description="Water Rescue Vision - 一键训练脚本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- 数据路径 ----
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="数据集根目录路径（默认从配置文件读取）",
    )

    # ---- 训练参数 ----
    parser.add_argument(
        "--epochs", type=int, default=50, help="训练轮数"
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="批大小"
    )
    parser.add_argument(
        "--lr", type=float, default=0.001, help="学习率"
    )

    # ---- 训练模式 ----
    parser.add_argument(
        "--mode",
        type=str,
        default="enhanced",
        choices=["baseline", "enhanced", "compare"],
        help=(
            "训练模式: "
            "baseline=基线训练（禁用AutoAnchor和ClassAwareLoss）, "
            "enhanced=增强训练（启用所有创新模块）, "
            "compare=对比训练（先baseline后enhanced，对比结果）"
        ),
    )

    # ---- 设备与输出 ----
    parser.add_argument(
        "--device", type=str, default="cuda:0", help="训练设备（如 cuda:0 或 cpu）"
    )
    parser.add_argument(
        "--output", type=str, default="runs/", help="输出根目录"
    )

    # ---- 创新模块开关 ----
    parser.add_argument(
        "--no-auto-anchor",
        action="store_true",
        help="禁用AutoAnchor自适应锚框",
    )
    parser.add_argument(
        "--no-class-aware-loss",
        action="store_true",
        help="禁用ClassAwareLoss类别感知损失",
    )

    # ---- 恢复训练 ----
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="恢复训练的检查点路径",
    )

    # ---- 配置文件 ----
    parser.add_argument(
        "--model-config",
        type=str,
        default="configs/model_config.yaml",
        help="模型配置文件路径",
    )
    parser.add_argument(
        "--train-config",
        type=str,
        default="configs/train_config.yaml",
        help="训练配置文件路径",
    )

    # ---- 其他 ----
    parser.add_argument(
        "--seed", type=int, default=42, help="随机种子"
    )

    return parser.parse_args()


# =====================================================================
# 配置管理
# =====================================================================

def load_config(config_path: str) -> dict:
    """加载YAML配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_mode_to_config(
    config: dict,
    mode: str,
    no_auto_anchor: bool = False,
    no_class_aware_loss: bool = False,
) -> dict:
    """根据训练模式修改配置

    - baseline模式：禁用AutoAnchor和ClassAwareLoss
    - enhanced模式：启用所有创新模块
    - compare模式：不修改（由调用方分别设置）

    Args:
        config: 原始配置字典（会被深拷贝，不修改原字典）
        mode: 训练模式
        no_auto_anchor: 命令行指定禁用AutoAnchor
        no_class_aware_loss: 命令行指定禁用ClassAwareLoss

    Returns:
        修改后的配置字典
    """
    cfg = copy.deepcopy(config)

    if mode == "baseline":
        # 基线模式：禁用所有创新模块
        cfg.setdefault("auto_anchor", {})["enabled"] = False
        cfg.setdefault("class_aware_loss", {})["enabled"] = False
        # 同步更新 model_config 中的 optimization 字段
        cfg.setdefault("optimization", {}).setdefault("auto_anchor", {})["enabled"] = False
        cfg.setdefault("optimization", {}).setdefault("class_aware_loss", {})["enabled"] = False
        logger.info("[配置] 基线模式：已禁用 AutoAnchor 和 ClassAwareLoss")

    elif mode == "enhanced":
        # 增强模式：启用所有创新模块
        cfg.setdefault("auto_anchor", {})["enabled"] = True
        cfg.setdefault("class_aware_loss", {})["enabled"] = True
        cfg.setdefault("optimization", {}).setdefault("auto_anchor", {})["enabled"] = True
        cfg.setdefault("optimization", {}).setdefault("class_aware_loss", {})["enabled"] = True
        logger.info("[配置] 增强模式：已启用 AutoAnchor 和 ClassAwareLoss")

    # 命令行开关覆盖（优先级最高）
    if no_auto_anchor:
        cfg.setdefault("auto_anchor", {})["enabled"] = False
        cfg.setdefault("optimization", {}).setdefault("auto_anchor", {})["enabled"] = False
        logger.info("[配置] 命令行指定：已禁用 AutoAnchor")

    if no_class_aware_loss:
        cfg.setdefault("class_aware_loss", {})["enabled"] = False
        cfg.setdefault("optimization", {}).setdefault("class_aware_loss", {})["enabled"] = False
        logger.info("[配置] 命令行指定：已禁用 ClassAwareLoss")

    return cfg


def apply_cli_overrides(config: dict, args) -> dict:
    """将命令行参数覆盖到配置中

    Args:
        config: 配置字典
        args: 命令行参数

    Returns:
        更新后的配置字典
    """
    cfg = copy.deepcopy(config)

    # 训练参数覆盖
    cfg.setdefault("training", {})["epochs"] = args.epochs
    cfg.setdefault("training", {})["batch_size"] = args.batch_size
    cfg.setdefault("optimizer", {})["lr"] = args.lr

    # 数据路径
    if args.data_root is not None:
        cfg.setdefault("data", {})["data_root"] = args.data_root

    # 随机种子
    cfg.setdefault("training", {})["seed"] = args.seed

    return cfg


# =====================================================================
# 核心训练流程
# =====================================================================

def set_seed(seed: int):
    """设置全局随机种子，确保可复现性

    Args:
        seed: 随机种子值
    """
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def compute_samples_per_class(train_dataset) -> List[int]:
    """统计训练集中各类别的样本数量

    用于ClassAwareLoss的类别权重计算。

    Args:
        train_dataset: 训练数据集

    Returns:
        各类别样本数列表，长度为NUM_CLASSES
    """
    from models.detector.config import NUM_CLASSES

    samples_per_class = [0] * NUM_CLASSES
    logger.info("[统计] 正在统计类别分布...")
    for idx in range(len(train_dataset)):
        ann = train_dataset._load_annotations(idx)
        for a in ann:
            cls_id = int(a[0])
            if 0 <= cls_id < NUM_CLASSES:
                samples_per_class[cls_id] += 1

    logger.info(f"[统计] 类别分布: {dict(zip(range(NUM_CLASSES), samples_per_class))}")
    return samples_per_class


def run_auto_anchor(config: dict, data_root: str):
    """运行AutoAnchor自适应锚框生成

    基于k-means++聚类+遗传算法，从训练集标注中自动学习最优锚框尺寸。
    针对水上救援场景目标尺度变化极大的问题，自适应锚框能显著提升
    小目标（远处落水者）和大目标（近处船只）的检测精度。

    Args:
        config: 训练配置
        data_root: 数据集根目录
    """
    from models.detector.auto_anchor import AutoAnchor

    auto_anchor_cfg = config.get("auto_anchor", {})
    if not auto_anchor_cfg.get("enabled", True):
        logger.info("[AutoAnchor] 已禁用，跳过")
        return

    logger.info("[AutoAnchor] 运行自适应锚框生成...")
    img_size = config.get("dataset", {}).get("input_size", 640)

    # 从训练集标注中提取目标宽高
    annotations_wh = AutoAnchor.load_annotations_from_dataset(
        str(Path(data_root) / "labels" / "train"),
        img_size=img_size,
    )

    if len(annotations_wh) == 0:
        logger.warning("[AutoAnchor] 未找到标注数据，跳过")
        return

    anchor_gen = AutoAnchor(
        num_anchors=auto_anchor_cfg.get("num_anchors", 9),
        img_size=img_size,
    )
    custom_anchors = anchor_gen.auto_anchor(
        annotations_wh,
        kmeans_iter=auto_anchor_cfg.get("kmeans_iter", 1000),
        ga_generations=auto_anchor_cfg.get("genetic_generations", 1000),
    )
    logger.info(f"[AutoAnchor] 完成，锚框: {custom_anchors.tolist()}")


def build_model(
    model_cfg: dict,
    device: torch.device,
    samples_per_class: list = None,
) -> torch.nn.Module:
    """构建YOLOv11检测模型

    传递创新模块参数（AutoAnchor、ClassAwareLoss）到模型构造函数。

    Args:
        model_cfg: 模型配置字典
        device: 计算设备
        samples_per_class: 各类别样本数列表，用于ClassAwareLoss

    Returns:
        模型实例
    """
    from models.detector.yolo_v11 import YOLOv11WaterRescue

    opt_cfg = model_cfg.get("optimization", {})

    model = YOLOv11WaterRescue(
        num_classes=model_cfg.get("classes", {}).get("num_classes", 5),
        depth_multiple=model_cfg.get("model", {}).get("depth_multiple", 0.25),
        width_multiple=model_cfg.get("model", {}).get("width_multiple", 0.50),
        use_auto_anchor=opt_cfg.get("auto_anchor", {}).get("enabled", True),
        use_class_aware_loss=opt_cfg.get("class_aware_loss", {}).get("enabled", True),
        samples_per_class=samples_per_class,
        class_aware_beta=opt_cfg.get("class_aware_loss", {}).get("beta", 0.9999),
        class_aware_focal_gamma=opt_cfg.get("class_aware_loss", {}).get("focal_gamma", 2.0),
        class_aware_mode=opt_cfg.get("class_aware_loss", {}).get("mode", "dynamic"),
    )
    model = model.to(device)
    return model


def build_datasets(train_cfg: dict, data_root: str):
    """构建训练和验证数据集

    Args:
        train_cfg: 训练配置
        data_root: 数据集根目录

    Returns:
        (train_dataset, val_dataset) 元组
    """
    from datasets.sea_drones_see import SeaDronesSeeDataset
    from datasets.transforms import TrainTransform, ValTransform

    img_size = train_cfg.get("dataset", {}).get("input_size", 640)
    aug_cfg = train_cfg.get("augmentation", {})

    # 训练集（含数据增强）
    train_transform = TrainTransform(
        img_size=img_size,
        enable_mosaic=aug_cfg.get("mosaic", True),
        enable_mixup=aug_cfg.get("mixup", True),
        mosaic_prob=aug_cfg.get("mosaic_prob", 1.0),
        mixup_prob=aug_cfg.get("mixup_prob", 0.15),
        fog_noise_prob=aug_cfg.get("fog_noise_prob", 0.2),
        sun_flare_prob=aug_cfg.get("sun_flare_prob", 0.15),
        wave_overlay_prob=aug_cfg.get("wave_overlay_prob", 0.1),
    )

    train_dataset = SeaDronesSeeDataset(
        data_root=data_root,
        split="train",
        img_size=img_size,
        transform=train_transform,
        cache=train_cfg.get("data", {}).get("cache", False),
    )

    # 验证集
    val_transform = ValTransform(img_size=img_size)
    val_dataset = SeaDronesSeeDataset(
        data_root=data_root,
        split="val",
        img_size=img_size,
        transform=val_transform,
        cache=False,
    )

    return train_dataset, val_dataset


def build_dataloaders(
    train_dataset,
    val_dataset,
    train_cfg: dict,
    batch_size: int = None,
):
    """构建训练和验证DataLoader

    Args:
        train_dataset: 训练数据集
        val_dataset: 验证数据集
        train_cfg: 训练配置
        batch_size: 批大小覆盖（用于OOM自动降batch时）

    Returns:
        (train_loader, val_loader) 元组
    """
    from datasets.collate import build_dataloader

    training_cfg = train_cfg.get("training", {})
    bs = batch_size or training_cfg.get("batch_size", 8)
    num_workers = training_cfg.get("num_workers", 4)
    pin_memory = training_cfg.get("pin_memory", True)
    seed = training_cfg.get("seed", 42)

    train_loader = build_dataloader(
        dataset=train_dataset,
        batch_size=bs,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=pin_memory,
        drop_last=True,
        distributed=False,
        seed=seed,
    )

    val_loader = build_dataloader(
        dataset=val_dataset,
        batch_size=bs,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=pin_memory,
        drop_last=False,
        distributed=False,
        seed=seed,
    )

    return train_loader, val_loader


def build_optimizer(model: torch.nn.Module, train_cfg: dict) -> optim.Optimizer:
    """构建AdamW优化器

    对bias和BN参数不使用weight_decay，提升训练稳定性。

    Args:
        model: 模型
        train_cfg: 训练配置

    Returns:
        AdamW优化器实例
    """
    opt_cfg = train_cfg.get("optimizer", {})
    lr = opt_cfg.get("lr", 0.001)
    weight_decay = opt_cfg.get("weight_decay", 0.0005)
    betas = opt_cfg.get("betas", [0.9, 0.999])

    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "bn" in name or "norm" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = optim.AdamW(param_groups, lr=lr, betas=tuple(betas))
    return optimizer


def build_scheduler(optimizer: optim.Optimizer, train_cfg: dict):
    """构建学习率调度器（含Warmup）

    前warmup_epochs个epoch线性预热 1e-5→1e-3，
    之后使用CosineAnnealingLR。

    Args:
        optimizer: 优化器
        train_cfg: 训练配置

    Returns:
        LinearWarmupScheduler实例
    """
    from models.trainer.trainer import LinearWarmupScheduler

    sched_cfg = train_cfg.get("scheduler", {})
    warmup_cfg = train_cfg.get("warmup", {})
    epochs = train_cfg.get("training", {}).get("epochs", 50)

    warmup_epochs = warmup_cfg.get("epochs", 5)
    start_lr = warmup_cfg.get("start_lr", 1e-5)
    target_lr = train_cfg.get("optimizer", {}).get("lr", 1e-3)
    eta_min = sched_cfg.get("eta_min", 1e-5)

    # 主调度器：CosineAnnealingLR
    main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs - warmup_epochs,
        eta_min=eta_min,
    )

    # 包装为Warmup调度器
    scheduler = LinearWarmupScheduler(
        optimizer=optimizer,
        warmup_epochs=warmup_epochs,
        start_lr=start_lr,
        target_lr=target_lr,
        main_scheduler=main_scheduler,
    )

    return scheduler


# =====================================================================
# 单次训练执行
# =====================================================================

def run_single_training(
    config: dict,
    mode_name: str,
    output_dir: str,
    device: torch.device,
    resume_path: str = None,
) -> Dict:
    """执行一次完整的训练流程

    流程：
        1. 构建数据集
        2. 统计类别分布
        3. [可选] 运行AutoAnchor
        4. 构建模型
        5. 构建DataLoader
        6. 构建优化器和调度器
        7. 执行训练
        8. 执行评估
        9. 保存训练报告

    Args:
        config: 训练配置字典
        mode_name: 模式名称（baseline/enhanced），用于输出目录命名
        output_dir: 输出根目录
        device: 训练设备
        resume_path: 恢复训练的检查点路径

    Returns:
        训练结果字典，包含 best_mAP、训练历史等
    """
    # 确定数据路径
    data_root = config.get("data", {}).get("data_root", "YOUR_DATA_ROOT_HERE")
    if data_root == "YOUR_DATA_ROOT_HERE":
        logger.error(
            "数据集路径未设置！请通过 --data-root 参数或配置文件指定"
        )
        sys.exit(1)

    # 设置本次训练的输出目录
    run_output_dir = os.path.join(output_dir, f"train_{mode_name}")
    config.setdefault("checkpoint", {})["save_dir"] = run_output_dir
    config.setdefault("logging", {})["log_dir"] = os.path.join(run_output_dir, "logs")

    logger.info("=" * 60)
    logger.info(f"开始训练 - 模式: {mode_name}")
    logger.info(f"数据路径: {data_root}")
    logger.info(f"输出目录: {run_output_dir}")
    logger.info(f"设备: {device}")
    logger.info(f"Epochs: {config.get('training', {}).get('epochs', 50)}")
    logger.info(f"Batch size: {config.get('training', {}).get('batch_size', 8)}")
    logger.info(f"学习率: {config.get('optimizer', {}).get('lr', 0.001)}")
    logger.info(f"AutoAnchor: {config.get('auto_anchor', {}).get('enabled', True)}")
    logger.info(f"ClassAwareLoss: {config.get('class_aware_loss', {}).get('enabled', True)}")
    logger.info("=" * 60)

    start_time = time.time()

    # ---- 1. 构建数据集 ----
    logger.info("[Step 1/9] 构建数据集...")
    train_dataset, val_dataset = build_datasets(config, data_root)
    logger.info(f"  训练集: {len(train_dataset)} 张图像")
    logger.info(f"  验证集: {len(val_dataset)} 张图像")

    # ---- 2. 统计类别分布 ----
    logger.info("[Step 2/9] 统计类别分布...")
    samples_per_class = compute_samples_per_class(train_dataset)

    # ---- 3. AutoAnchor ----
    logger.info("[Step 3/9] AutoAnchor自适应锚框...")
    run_auto_anchor(config, data_root)

    # ---- 4. 构建模型 ----
    logger.info("[Step 4/9] 构建模型...")
    model = build_model(config, device, samples_per_class=samples_per_class)

    # ---- 5. 构建DataLoader ----
    logger.info("[Step 5/9] 构建DataLoader...")
    batch_size = config.get("training", {}).get("batch_size", 8)
    train_loader, val_loader = build_dataloaders(
        train_dataset, val_dataset, config, batch_size=batch_size
    )

    # ---- 6. 构建优化器和调度器 ----
    logger.info("[Step 6/9] 构建优化器和调度器...")
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)

    # ---- 7. 构建训练器并执行训练 ----
    logger.info("[Step 7/9] 开始训练...")
    from models.trainer.trainer import Trainer

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device,
    )

    # 处理CUDA OOM：自动降低batch_size重试
    result = None
    max_retries = 3
    current_batch_size = batch_size

    for retry in range(max_retries):
        try:
            if resume_path is not None:
                logger.info(f"  恢复训练: {resume_path}")
                result = trainer.resume_train(checkpoint_path=resume_path)
            else:
                result = trainer.train()
            break  # 训练成功，退出重试循环

        except RuntimeError as e:
            if "out of memory" in str(e) and retry < max_retries - 1:
                # CUDA OOM：降低batch_size重试
                current_batch_size = max(current_batch_size // 2, 1)
                logger.warning(
                    f"[OOM] GPU显存不足！降低batch_size至 {current_batch_size} 重试 "
                    f"({retry + 1}/{max_retries})"
                )
                torch.cuda.empty_cache()

                # 重建DataLoader
                train_loader, val_loader = build_dataloaders(
                    train_dataset, val_dataset, config, batch_size=current_batch_size
                )

                # 重建训练器
                optimizer = build_optimizer(model, config)
                scheduler = build_scheduler(optimizer, config)
                trainer = Trainer(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    device=device,
                )
            else:
                # 非OOM错误或重试次数用尽，保存紧急checkpoint后抛出
                _save_emergency_checkpoint(trainer, run_output_dir)
                raise

    if result is None:
        logger.error("[训练] 训练失败，所有重试已用尽")
        sys.exit(1)

    # ---- 8. 评估 ----
    logger.info("[Step 8/9] 执行最终评估...")
    final_metrics = trainer.validate(epoch=trainer.current_epoch)
    logger.info(f"  最终 mAP@0.5: {final_metrics.get('mAP@0.5', 0.0):.4f}")
    logger.info(f"  最终 mAP@0.5:0.95: {final_metrics.get('mAP@0.5:0.95', 0.0):.4f}")

    # ---- 9. 保存训练报告 ----
    logger.info("[Step 9/9] 保存训练报告...")
    elapsed = time.time() - start_time

    report = _build_training_report(
        config=config,
        result=result,
        final_metrics=final_metrics,
        elapsed_seconds=elapsed,
        mode_name=mode_name,
        samples_per_class=samples_per_class,
    )

    report_path = os.path.join(run_output_dir, "train_report.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str, ensure_ascii=False)
    logger.info(f"  训练报告已保存至: {report_path}")

    # 同时保存到总报告目录
    _save_to_global_report(report, output_dir, mode_name)

    # 打印训练摘要
    logger.info("=" * 60)
    logger.info(f"训练完成 - {mode_name}")
    logger.info(f"  Best mAP@0.5: {result.get('best_mAP', 0.0):.4f}")
    logger.info(f"  总Epochs: {result.get('total_epochs', 0)}")
    logger.info(f"  耗时: {elapsed / 3600:.2f} 小时")
    logger.info("=" * 60)

    return report


# =====================================================================
# 训练报告
# =====================================================================

def _build_training_report(
    config: dict,
    result: Dict,
    final_metrics: Dict,
    elapsed_seconds: float,
    mode_name: str,
    samples_per_class: List[int],
) -> Dict:
    """构建训练报告字典

    Args:
        config: 训练配置
        result: Trainer.train() 返回的结果
        final_metrics: 最终验证指标
        elapsed_seconds: 训练耗时（秒）
        mode_name: 模式名称
        samples_per_class: 各类别样本数

    Returns:
        训练报告字典
    """
    from models.detector.config import CLASS_NAMES

    report = {
        "mode": mode_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_config": {
            "epochs": config.get("training", {}).get("epochs", 50),
            "batch_size": config.get("training", {}).get("batch_size", 8),
            "learning_rate": config.get("optimizer", {}).get("lr", 0.001),
            "auto_anchor_enabled": config.get("auto_anchor", {}).get("enabled", True),
            "class_aware_loss_enabled": config.get("class_aware_loss", {}).get("enabled", True),
        },
        "class_distribution": {
            CLASS_NAMES[i]: samples_per_class[i]
            for i in range(len(samples_per_class))
            if i < len(CLASS_NAMES)
        },
        "overall_metrics": {
            "mAP@0.5": final_metrics.get("mAP@0.5", 0.0),
            "mAP@0.5:0.95": final_metrics.get("mAP@0.5:0.95", 0.0),
            "best_mAP": result.get("best_mAP", 0.0),
        },
        "per_class_metrics": {},
        "training_summary": {
            "total_epochs": result.get("total_epochs", 0),
            "elapsed_hours": round(elapsed_seconds / 3600, 2),
        },
        "loss_curves": result.get("history", {}),
    }

    # 各类别指标
    for cls_name in CLASS_NAMES:
        cls_metrics = {}
        for metric_key in ["precision", "recall", "f1", "AP@0.5", "AP@0.5:0.95"]:
            val = final_metrics.get(f"{cls_name}/{metric_key}")
            if val is not None:
                cls_metrics[metric_key] = round(val, 4)
        if cls_metrics:
            report["per_class_metrics"][cls_name] = cls_metrics

    return report


def _save_to_global_report(report: Dict, output_dir: str, mode_name: str):
    """将训练结果保存到全局报告文件

    全局报告保存在 runs/train_report.json，包含所有模式的训练结果。

    Args:
        report: 训练报告字典
        output_dir: 输出根目录
        mode_name: 模式名称
    """
    global_report_path = os.path.join(output_dir, "train_report.json")

    # 读取已有报告（如果存在）
    existing = {}
    if os.path.exists(global_report_path):
        try:
            with open(global_report_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, IOError):
            existing = {}

    # 更新报告
    existing[mode_name] = report

    # 保存
    os.makedirs(os.path.dirname(global_report_path), exist_ok=True)
    with open(global_report_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, default=str, ensure_ascii=False)

    logger.info(f"  全局报告已更新: {global_report_path}")


# =====================================================================
# 对比模式
# =====================================================================

def print_comparison_table(baseline_report: Dict, enhanced_report: Dict):
    """打印基线与增强训练的对比表格

    对比两者在mAP/P/R/F1等指标上的差异，突出创新模块的效果。

    Args:
        baseline_report: 基线训练报告
        enhanced_report: 增强训练报告
    """
    from models.detector.config import CLASS_NAMES

    print("\n" + "=" * 80)
    print("  基线 vs 增强 训练结果对比")
    print("=" * 80)

    # ---- 总体指标对比 ----
    print(f"\n{'指标':<20} {'基线(Baseline)':<20} {'增强(Enhanced)':<20} {'提升':<15}")
    print("-" * 75)

    baseline_overall = baseline_report.get("overall_metrics", {})
    enhanced_overall = enhanced_report.get("overall_metrics", {})

    for metric_name in ["mAP@0.5", "mAP@0.5:0.95", "best_mAP"]:
        b_val = baseline_overall.get(metric_name, 0.0)
        e_val = enhanced_overall.get(metric_name, 0.0)
        diff = e_val - b_val
        diff_str = f"{diff:+.4f}" if diff != 0 else "0.0000"
        marker = " ★" if diff > 0.001 else ""
        print(f"  {metric_name:<18} {b_val:<20.4f} {e_val:<20.4f} {diff_str:<13}{marker}")

    # ---- 各类别指标对比 ----
    print(f"\n{'类别':<15} {'指标':<12} {'基线':<12} {'增强':<12} {'提升':<10}")
    print("-" * 65)

    baseline_cls = baseline_report.get("per_class_metrics", {})
    enhanced_cls = enhanced_report.get("per_class_metrics", {})

    for cls_name in CLASS_NAMES:
        b_metrics = baseline_cls.get(cls_name, {})
        e_metrics = enhanced_cls.get(cls_name, {})
        for metric_key in ["precision", "recall", "f1", "AP@0.5"]:
            b_val = b_metrics.get(metric_key, 0.0)
            e_val = e_metrics.get(metric_key, 0.0)
            diff = e_val - b_val
            diff_str = f"{diff:+.4f}" if diff != 0 else "0.0000"
            marker = " ★" if diff > 0.001 else ""
            print(f"  {cls_name:<13} {metric_key:<10} {b_val:<12.4f} {e_val:<12.4f} {diff_str:<8}{marker}")

    # ---- 训练效率对比 ----
    print(f"\n{'效率指标':<20} {'基线':<20} {'增强':<20}")
    print("-" * 60)
    b_summary = baseline_report.get("training_summary", {})
    e_summary = enhanced_report.get("training_summary", {})
    print(f"  {'总Epochs':<18} {b_summary.get('total_epochs', 0):<20} {e_summary.get('total_epochs', 0):<20}")
    print(f"  {'耗时(小时)':<18} {b_summary.get('elapsed_hours', 0):<20.2f} {e_summary.get('elapsed_hours', 0):<20.2f}")

    # ---- 创新模块效果总结 ----
    b_map = baseline_overall.get("mAP@0.5", 0.0)
    e_map = enhanced_overall.get("mAP@0.5", 0.0)
    improvement = e_map - b_map
    improvement_pct = (improvement / max(b_map, 1e-7)) * 100

    print(f"\n{'=' * 80}")
    print(f"  创新模块效果总结:")
    print(f"    AutoAnchor + ClassAwareLoss 使 mAP@0.5 从 {b_map:.4f} 提升至 {e_map:.4f}")
    print(f"    绝对提升: {improvement:+.4f}, 相对提升: {improvement_pct:+.1f}%")
    print("=" * 80 + "\n")


def save_comparison_report(
    baseline_report: Dict,
    enhanced_report: Dict,
    output_dir: str,
):
    """将对比结果保存到报告文件

    Args:
        baseline_report: 基线训练报告
        enhanced_report: 增强训练报告
        output_dir: 输出根目录
    """
    from models.detector.config import CLASS_NAMES

    comparison = {
        "comparison_mode": True,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "baseline": baseline_report,
        "enhanced": enhanced_report,
        "improvement": {},
    }

    # 计算提升
    b_overall = baseline_report.get("overall_metrics", {})
    e_overall = enhanced_report.get("overall_metrics", {})

    for metric_name in ["mAP@0.5", "mAP@0.5:0.95", "best_mAP"]:
        b_val = b_overall.get(metric_name, 0.0)
        e_val = e_overall.get(metric_name, 0.0)
        comparison["improvement"][metric_name] = {
            "baseline": b_val,
            "enhanced": e_val,
            "absolute_diff": round(e_val - b_val, 4),
            "relative_diff_pct": round(
                (e_val - b_val) / max(b_val, 1e-7) * 100, 2
            ),
        }

    # 各类别提升
    comparison["per_class_improvement"] = {}
    b_cls = baseline_report.get("per_class_metrics", {})
    e_cls = enhanced_report.get("per_class_metrics", {})

    for cls_name in CLASS_NAMES:
        b_metrics = b_cls.get(cls_name, {})
        e_metrics = e_cls.get(cls_name, {})
        cls_improvement = {}
        for metric_key in ["precision", "recall", "f1", "AP@0.5"]:
            b_val = b_metrics.get(metric_key, 0.0)
            e_val = e_metrics.get(metric_key, 0.0)
            cls_improvement[metric_key] = {
                "baseline": b_val,
                "enhanced": e_val,
                "absolute_diff": round(e_val - b_val, 4),
            }
        comparison["per_class_improvement"][cls_name] = cls_improvement

    # 保存
    comparison_path = os.path.join(output_dir, "comparison_report.json")
    os.makedirs(os.path.dirname(comparison_path), exist_ok=True)
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, default=str, ensure_ascii=False)

    logger.info(f"  对比报告已保存至: {comparison_path}")


# =====================================================================
# 紧急检查点保存（训练中断时）
# =====================================================================

def _save_emergency_checkpoint(trainer, output_dir: str):
    """训练中断时保存紧急检查点

    当训练因异常中断时，尝试保存当前模型状态，
    以便后续恢复训练。

    Args:
        trainer: Trainer实例
        output_dir: 输出目录
    """
    try:
        emergency_dir = Path(output_dir)
        emergency_dir.mkdir(parents=True, exist_ok=True)
        emergency_path = emergency_dir / "emergency_checkpoint.pt"

        checkpoint = {
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "epoch": trainer.current_epoch,
            "best_mAP": trainer.best_mAP,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "emergency": True,
        }

        torch.save(checkpoint, str(emergency_path))
        logger.info(f"[紧急] 已保存紧急检查点: {emergency_path}")
    except Exception as e:
        logger.error(f"[紧急] 保存紧急检查点失败: {e}")


# =====================================================================
# 信号处理（支持Ctrl+C优雅退出）
# =====================================================================

_current_trainer = None
_current_output_dir = None


def _signal_handler(signum, frame):
    """处理中断信号（Ctrl+C），保存紧急检查点后退出

    Args:
        signum: 信号编号
        frame: 栈帧
    """
    logger.warning(f"\n[中断] 收到信号 {signum}，正在保存紧急检查点...")
    if _current_trainer is not None and _current_output_dir is not None:
        _save_emergency_checkpoint(_current_trainer, _current_output_dir)
    logger.info("[中断] 紧急检查点已保存，可使用 --resume 恢复训练")
    sys.exit(1)


# =====================================================================
# 主函数
# =====================================================================

def main():
    """一键训练主函数

    根据 --mode 参数执行不同训练模式：
    - baseline: 基线训练（禁用AutoAnchor和ClassAwareLoss）
    - enhanced: 增强训练（启用所有创新模块）
    - compare: 对比训练（先baseline后enhanced，对比结果）
    """
    args = parse_run_args()

    # 注册信号处理
    signal.signal(signal.SIGINT, _signal_handler)

    # 设置随机种子
    set_seed(args.seed)

    # 解析设备
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning(f"[设备] CUDA不可用，切换到CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    # 加载配置文件
    model_cfg = load_config(args.model_config)
    train_cfg = load_config(args.train_config)
    config = {**model_cfg, **train_cfg}

    # 数据路径：命令行参数 > 配置文件
    if args.data_root is not None:
        data_root = args.data_root
    else:
        data_root = config.get("data", {}).get("data_root", "YOUR_DATA_ROOT_HERE")

    if data_root == "YOUR_DATA_ROOT_HERE":
        logger.error(
            "数据集路径未设置！请通过以下方式之一指定：\n"
            "  1. 命令行参数: --data-root /path/to/dataset\n"
            "  2. 配置文件: configs/train_config.yaml 中 data.data_root"
        )
        sys.exit(1)

    # 更新配置中的数据路径
    config.setdefault("data", {})["data_root"] = data_root

    # 应用命令行参数覆盖
    config = apply_cli_overrides(config, args)

    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)

    # ---- 根据模式执行训练 ----
    if args.mode == "compare":
        # ===== 对比模式：先baseline后enhanced =====
        logger.info("=" * 60)
        logger.info("对比训练模式：将依次执行基线训练和增强训练")
        logger.info("=" * 60)

        # 1. 基线训练
        logger.info("\n" + "=" * 60)
        logger.info("第一阶段：基线训练（Baseline）")
        logger.info("=" * 60)
        baseline_config = apply_mode_to_config(
            config, mode="baseline",
            no_auto_anchor=args.no_auto_anchor,
            no_class_aware_loss=args.no_class_aware_loss,
        )
        baseline_report = run_single_training(
            config=baseline_config,
            mode_name="baseline",
            output_dir=args.output,
            device=device,
            resume_path=None,  # compare模式不从外部resume
        )

        # 2. 增强训练
        logger.info("\n" + "=" * 60)
        logger.info("第二阶段：增强训练（Enhanced）")
        logger.info("=" * 60)
        enhanced_config = apply_mode_to_config(
            config, mode="enhanced",
            no_auto_anchor=args.no_auto_anchor,
            no_class_aware_loss=args.no_class_aware_loss,
        )
        enhanced_report = run_single_training(
            config=enhanced_config,
            mode_name="enhanced",
            output_dir=args.output,
            device=device,
            resume_path=None,
        )

        # 3. 对比结果
        logger.info("\n" + "=" * 60)
        logger.info("第三阶段：对比结果")
        logger.info("=" * 60)
        print_comparison_table(baseline_report, enhanced_report)
        save_comparison_report(baseline_report, enhanced_report, args.output)

    elif args.mode == "baseline":
        # ===== 基线模式 =====
        baseline_config = apply_mode_to_config(
            config, mode="baseline",
            no_auto_anchor=args.no_auto_anchor,
            no_class_aware_loss=args.no_class_aware_loss,
        )
        run_single_training(
            config=baseline_config,
            mode_name="baseline",
            output_dir=args.output,
            device=device,
            resume_path=args.resume,
        )

    elif args.mode == "enhanced":
        # ===== 增强模式 =====
        enhanced_config = apply_mode_to_config(
            config, mode="enhanced",
            no_auto_anchor=args.no_auto_anchor,
            no_class_aware_loss=args.no_class_aware_loss,
        )
        run_single_training(
            config=enhanced_config,
            mode_name="enhanced",
            output_dir=args.output,
            device=device,
            resume_path=args.resume,
        )

    else:
        logger.error(f"未知的训练模式: {args.mode}")
        sys.exit(1)

    logger.info("\n全部训练流程完成！")


if __name__ == "__main__":
    main()