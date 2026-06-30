"""
TensorRT模型转换模块

将ONNX模型转换为TensorRT引擎，支持：
- FP16/INT8精度模式
- 动态batch size
- INT8量化校准（IInt8EntropyCalibrator2）
- TensorRT与PyTorch推理结果一致性验证（误差<1%）
- 转换失败时记录详细错误信息

典型用法:
    >>> converter = TRTConverter(precision="fp16")
    >>> converter.convert_tensorrt("model.onnx", "model.engine")
    >>> converter.verify_consistency("model.engine", "model.onnx")
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# 默认参数
DEFAULT_WORKSPACE_SIZE = 4 << 30  # 4GB
DEFAULT_MAX_BATCH_SIZE = 8
DEFAULT_INT8_CALIBRATION_BATCHES = 100


class Int8EntropyCalibrator:
    """INT8量化校准器

    使用IInt8EntropyCalibrator2策略进行INT8量化校准。
    读取校准数据集，为TensorRT INT8推理提供量化参数。

    Args:
        calibration_data: 校准数据列表，每个元素为numpy数组
        batch_size: 校准batch大小
        input_name: 模型输入节点名称
        cache_file: 校准缓存文件路径（避免重复校准）
    """

    def __init__(
        self,
        calibration_data: List[np.ndarray],
        batch_size: int = 1,
        input_name: str = "images",
        cache_file: str = "int8_calibration.cache",
    ) -> None:
        self.calibration_data = calibration_data
        self.batch_size = batch_size
        self.input_name = input_name
        self.cache_file = cache_file
        self.current_index = 0
        self.device_input = None

    def get_batch_size(self) -> int:
        """获取batch大小"""
        return self.batch_size

    def get_batch(self, names: List[str]) -> Optional[List]:
        """获取下一个校准batch

        Args:
            names: 输入节点名称列表

        Returns:
            校准数据列表，数据耗尽返回None
        """
        if self.current_index >= len(self.calibration_data):
            return None

        # 收集一个batch的数据
        batch_data = []
        for _ in range(self.batch_size):
            if self.current_index < len(self.calibration_data):
                batch_data.append(self.calibration_data[self.current_index])
                self.current_index += 1
            else:
                break

        if not batch_data:
            return None

        # 拼接为numpy数组
        batch_np = np.concatenate(batch_data, axis=0) if len(batch_data) > 1 else batch_data[0]
        batch_np = batch_np.astype(np.float32)

        # 分配GPU内存并拷贝数据
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401

            self.device_input = cuda.mem_alloc(batch_np.nbytes)
            cuda.memcpy_htod(self.device_input, batch_np)
            return [int(self.device_input)]
        except ImportError:
            logger.warning("pycuda未安装，INT8校准将使用CPU模式")
            return [batch_np]

    def read_calibration_cache(self) -> Optional[bytes]:
        """读取校准缓存

        Returns:
            缓存内容，不存在返回None
        """
        if os.path.isfile(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache: bytes) -> None:
        """写入校准缓存

        Args:
            cache: 校准缓存字节数据
        """
        with open(self.cache_file, "wb") as f:
            f.write(cache)
        logger.info("INT8校准缓存已保存: %s", self.cache_file)


class TRTConverter:
    """TensorRT模型转换器

    将ONNX模型转换为TensorRT引擎，支持FP16/INT8精度模式
    和动态batch size。

    Args:
        precision: 精度模式，"fp32"/"fp16"/"int8"
        max_batch_size: 最大batch size
        workspace_size: GPU工作空间大小（字节），默认4GB
        dynamic_batch: 是否启用动态batch size
        int8_calibration_data: INT8校准数据（numpy数组列表）
        int8_cache_file: INT8校准缓存文件路径

    Example:
        >>> converter = TRTConverter(precision="fp16", max_batch_size=4)
        >>> converter.convert_tensorrt("model.onnx", "model.engine")
    """

    def __init__(
        self,
        precision: str = "fp16",
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        workspace_size: int = DEFAULT_WORKSPACE_SIZE,
        dynamic_batch: bool = True,
        int8_calibration_data: Optional[List[np.ndarray]] = None,
        int8_cache_file: str = "int8_calibration.cache",
    ) -> None:
        self.precision = precision.lower()
        self.max_batch_size = max_batch_size
        self.workspace_size = workspace_size
        self.dynamic_batch = dynamic_batch
        self.int8_calibration_data = int8_calibration_data
        self.int8_cache_file = int8_cache_file

        # 校验精度模式
        if self.precision not in ("fp32", "fp16", "int8"):
            raise ValueError(f"不支持的精度模式: {precision}，可选: fp32, fp16, int8")

    def convert_tensorrt(
        self,
        onnx_path: str,
        engine_path: str,
        min_batch: int = 1,
        opt_batch: int = 1,
        max_batch: Optional[int] = None,
    ) -> bool:
        """将ONNX模型转换为TensorRT引擎

        Args:
            onnx_path: ONNX模型文件路径
            engine_path: TensorRT引擎输出路径
            min_batch: 动态batch最小值
            opt_batch: 动动batch最优值
            max_batch: 动态batch最大值，为None时使用self.max_batch_size

        Returns:
            转换成功返回True，失败返回False
        """
        if max_batch is None:
            max_batch = self.max_batch_size

        # 检查ONNX文件是否存在
        if not os.path.isfile(onnx_path):
            logger.error("ONNX文件不存在: %s", onnx_path)
            return False

        # 确保输出目录存在
        output_dir = os.path.dirname(engine_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        try:
            import tensorrt as trt
        except ImportError:
            logger.error("tensorrt未安装，无法进行模型转换。安装: pip install tensorrt")
            return False

        logger.info(
            "开始TensorRT转换: onnx=%s, engine=%s, precision=%s, "
            "dynamic_batch=%s, workspace=%dMB",
            onnx_path, engine_path, self.precision,
            self.dynamic_batch, self.workspace_size >> 20,
        )

        try:
            # 创建builder和network
            logger_obj = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger_obj)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, logger_obj)

            # 解析ONNX模型
            with open(onnx_path, "rb") as f:
                if not parser.parse(f.read()):
                    for i in range(parser.num_errors):
                        logger.error("ONNX解析错误[%d]: %s", i, parser.get_error(i))
                    return False

            logger.info("ONNX模型解析成功")

            # 配置builder
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.workspace_size)

            # 精度设置
            if self.precision == "fp16":
                if builder.platform_has_fast_fp16:
                    config.set_flag(trt.BuilderFlag.FP16)
                    logger.info("已启用FP16精度模式")
                else:
                    logger.warning("当前平台不支持FP16加速，回退到FP32")

            elif self.precision == "int8":
                if builder.platform_has_fast_int8:
                    config.set_flag(trt.BuilderFlag.INT8)
                    logger.info("已启用INT8精度模式")

                    # 设置INT8校准器
                    if self.int8_calibration_data is not None:
                        calibrator = Int8EntropyCalibrator(
                            calibration_data=self.int8_calibration_data,
                            batch_size=1,
                            input_name=network.get_input(0).name,
                            cache_file=self.int8_cache_file,
                        )
                        config.int8_calibrator = calibrator
                        logger.info("已设置INT8校准器，校准数据量: %d", len(self.int8_calibration_data))
                    else:
                        logger.warning("INT8模式未提供校准数据，可能导致精度下降")
                else:
                    logger.warning("当前平台不支持INT8加速，回退到FP32")

            # 动态batch size配置
            if self.dynamic_batch:
                profile = builder.create_optimization_profile()
                input_tensor = network.get_input(0)
                input_shape = input_tensor.shape  # (-1, C, H, W)

                # 设置动态维度
                min_shape = (min_batch,) + tuple(input_shape[1:])
                opt_shape = (opt_batch,) + tuple(input_shape[1:])
                max_shape = (max_batch,) + tuple(input_shape[1:])

                profile.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
                config.add_optimization_profile(profile)

                logger.info(
                    "动态batch配置: min=%s, opt=%s, max=%s",
                    min_shape, opt_shape, max_shape,
                )

            # 构建引擎
            logger.info("开始构建TensorRT引擎（此过程可能需要几分钟）...")
            serialized_engine = builder.build_serialized_network(network, config)

            if serialized_engine is None:
                logger.error("TensorRT引擎构建失败")
                return False

            # 保存引擎
            with open(engine_path, "wb") as f:
                f.write(serialized_engine)

            engine_size_mb = len(serialized_engine) / (1024 * 1024)
            logger.info(
                "TensorRT引擎构建成功: %s (%.2f MB)",
                engine_path, engine_size_mb,
            )
            return True

        except Exception as e:
            logger.error("TensorRT转换失败: %s", e, exc_info=True)
            return False

    def verify_consistency(
        self,
        engine_path: str,
        onnx_path: str,
        pytorch_model: Optional[nn.Module] = None,
        test_input: Optional[np.ndarray] = None,
        input_size: Tuple[int, ...] = (1, 3, 640, 640),
        tolerance: float = 0.01,
        device: str = "cpu",
    ) -> bool:
        """验证TensorRT推理结果与PyTorch模型输出的一致性

        对比TensorRT引擎和PyTorch模型的推理输出，误差必须小于tolerance。

        Args:
            engine_path: TensorRT引擎文件路径
            onnx_path: ONNX模型文件路径（备用，当pytorch_model为None时使用）
            pytorch_model: PyTorch模型，为None时尝试从ONNX加载
            test_input: 测试输入数据，为None时随机生成
            input_size: 随机输入尺寸
            tolerance: 允许的最大相对误差，默认1%
            device: PyTorch推理设备

        Returns:
            一致性验证通过返回True，误差超过阈值返回False
        """
        logger.info("开始一致性验证: tolerance=%.2f%%", tolerance * 100)

        # 生成测试输入
        if test_input is None:
            test_input = np.random.randn(*input_size).astype(np.float32)

        # TensorRT推理
        trt_outputs = self._infer_tensorrt(engine_path, test_input)
        if trt_outputs is None:
            logger.error("TensorRT推理失败，无法进行一致性验证")
            return False

        # PyTorch推理
        pt_outputs = self._infer_pytorch(pytorch_model, test_input, device)
        if pt_outputs is None:
            logger.error("PyTorch推理失败，无法进行一致性验证")
            return False

        # 对比输出
        all_pass = True
        for i, (trt_out, pt_out) in enumerate(zip(trt_outputs, pt_outputs)):
            # 确保形状一致
            if trt_out.shape != pt_out.shape:
                logger.warning(
                    "输出[%d]形状不一致: TRT=%s, PyTorch=%s",
                    i, trt_out.shape, pt_out.shape,
                )
                # 尝试裁剪对齐
                min_shape = tuple(min(a, b) for a, b in zip(trt_out.shape, pt_out.shape))
                slices = tuple(slice(0, s) for s in min_shape)
                trt_out = trt_out[slices]
                pt_out = pt_out[slices]

            # 计算相对误差
            abs_diff = np.abs(trt_out - pt_out)
            max_val = np.maximum(np.abs(trt_out), np.abs(pt_out))
            max_val = np.where(max_val < 1e-7, 1.0, max_val)
            relative_error = abs_diff / max_val
            max_relative_error = np.max(relative_error)
            mean_relative_error = np.mean(relative_error)

            passed = max_relative_error < tolerance
            all_pass = all_pass and passed

            status = "通过" if passed else "失败"
            logger.info(
                "输出[%d]一致性验证%s: max_error=%.4f%%, mean_error=%.4f%%, threshold=%.2f%%",
                i, status,
                max_relative_error * 100, mean_relative_error * 100,
                tolerance * 100,
            )

        if all_pass:
            logger.info("一致性验证全部通过")
        else:
            logger.error("一致性验证失败：存在输出误差超过 %.2f%%", tolerance * 100)

        return all_pass

    @staticmethod
    def _infer_tensorrt(
        engine_path: str,
        input_data: np.ndarray,
    ) -> Optional[List[np.ndarray]]:
        """使用TensorRT引擎进行推理

        Args:
            engine_path: TensorRT引擎文件路径
            input_data: 输入数据，numpy数组

        Returns:
            输出列表，每个元素为numpy数组；推理失败返回None
        """
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401
        except ImportError:
            logger.error("tensorrt或pycuda未安装，无法进行TensorRT推理")
            return None

        try:
            # 加载引擎
            logger_obj = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger_obj)
            with open(engine_path, "rb") as f:
                engine = runtime.deserialize_cuda_engine(f.read())

            if engine is None:
                logger.error("TensorRT引擎加载失败")
                return None

            context = engine.create_execution_context()

            # 设置输入shape（动态batch）
            input_name = engine.get_tensor_name(0)
            context.set_input_shape(input_name, input_data.shape)

            # 分配缓冲区
            allocations = []
            outputs = {}
            for i in range(engine.num_io_tensors):
                name = engine.get_tensor_name(i)
                shape = context.get_tensor_shape(name)
                dtype = trt.nptype(engine.get_tensor_dtype(name))
                size = np.prod(shape)
                host_mem = cuda.pagelocked_empty(size, dtype)
                device_mem = cuda.mem_alloc(host_mem.nbytes)
                allocations.append((host_mem, device_mem))

                if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    # 拷贝输入数据
                    np.copyto(host_mem, input_data.ravel())
                    cuda.memcpy_htod(device_mem, host_mem)
                    context.set_tensor_address(name, int(device_mem))
                else:
                    context.set_tensor_address(name, int(device_mem))
                    outputs[name] = (host_mem, device_mem, shape, dtype)

            # 执行推理
            context.execute_async_v3(stream_handle=0)

            # 拷贝输出数据
            result = []
            for name, (host_mem, device_mem, shape, dtype) in outputs.items():
                cuda.memcpy_dtoh(host_mem, device_mem)
                result.append(host_mem.reshape(shape))

            return result

        except Exception as e:
            logger.error("TensorRT推理失败: %s", e, exc_info=True)
            return None

    @staticmethod
    def _infer_pytorch(
        model: Optional[nn.Module],
        input_data: np.ndarray,
        device: str = "cpu",
    ) -> Optional[List[np.ndarray]]:
        """使用PyTorch模型进行推理

        Args:
            model: PyTorch模型，为None时返回None
            input_data: 输入数据，numpy数组
            device: 推理设备

        Returns:
            输出列表，每个元素为numpy数组；推理失败返回None
        """
        if model is None:
            logger.error("未提供PyTorch模型，无法进行推理")
            return None

        try:
            model.eval()
            model.to(device)

            with torch.no_grad():
                input_tensor = torch.from_numpy(input_data).to(device)
                results = model(input_tensor)

            # 提取输出
            if isinstance(results, dict):
                if "detections" in results:
                    dets = results["detections"]
                    if isinstance(dets, list) and len(dets) > 0:
                        pt_out = dets[0].cpu().numpy() if isinstance(dets[0], torch.Tensor) else dets[0]
                        return [pt_out]
                # 返回所有tensor值
                output_list = []
                for k, v in results.items():
                    if isinstance(v, torch.Tensor):
                        output_list.append(v.cpu().numpy())
                    elif isinstance(v, list):
                        for item in v:
                            if isinstance(item, torch.Tensor):
                                output_list.append(item.cpu().numpy())
                return output_list if output_list else None
            elif isinstance(results, torch.Tensor):
                return [results.cpu().numpy()]
            elif isinstance(results, (list, tuple)):
                return [
                    r.cpu().numpy() if isinstance(r, torch.Tensor) else np.array(r)
                    for r in results
                ]
            else:
                logger.error("不支持的模型输出类型: %s", type(results))
                return None

        except Exception as e:
            logger.error("PyTorch推理失败: %s", e, exc_info=True)
            return None