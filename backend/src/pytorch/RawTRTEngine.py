"""A TensorRT plan built by the raw builder, wrapped as a module.

Why this exists: torch_tensorrt.dynamo.compile does not preserve the myelin fusion that the head
padding unlocks (ledger E19). The same graph built by `trt.Builder` from ONNX is 5.8% faster
(57.51 -> 54.15 ms) and keeps 17 fused subgraphs where the app's path turns the padding into a 71%
regression. This module is the seam that lets the app build and run that plan instead.

It is deliberately narrow: one input, one output, shapes fixed per resolution, the stream is torch's
current stream, and buffers are cached per shape so a render does not allocate a 4K output every
frame.
"""
import collections

import torch

# RTX aliases `tensorrt` after torch_tensorrt installs its proxy; import it first when the
# selected stack is RTX so a direct import of this module does not lose that alias.
try:
    from .trt_flavor import FLAVOR_RTX, active_flavor
    if active_flavor() == FLAVOR_RTX:
        import torch_tensorrt  # noqa: F401
except Exception:
    pass
import tensorrt as trt

from ..utils.util import log

_DTYPES = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT8: torch.int8,
    trt.DataType.BOOL: torch.bool,
}

_logger = trt.Logger(trt.Logger.ERROR)


class RawTRTEngine(torch.nn.Module):
    """Wraps a serialized TensorRT plan in the module interface the pipeline expects."""

    def __init__(self, plan_path: str):
        super().__init__()
        self.plan_path = plan_path
        self._engine = None
        self._context = None
        self._input_name = None
        self._output_name = None
        self._input_dtype = None
        self._output_dtype = None
        self._output_shape = None
        self._output = None

    # -- lazy, so building the module in one process and running it in another both work
    def _ensure(self):
        if self._engine is not None:
            return
        with open(self.plan_path, "rb") as handle:
            engine = trt.Runtime(_logger).deserialize_cuda_engine(handle.read())
        if engine is None:
            raise RuntimeError(f"could not deserialize {self.plan_path}")
        self._engine = engine
        self._context = engine.create_execution_context()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self._input_name = next(n for n in names
                                if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self._output_name = next(n for n in names
                                 if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self._input_dtype = _DTYPES[engine.get_tensor_dtype(self._input_name)]
        self._output_dtype = _DTYPES[engine.get_tensor_dtype(self._output_name)]
        self._output_shape = tuple(engine.get_tensor_shape(self._output_name))
        log(f"raw TensorRT engine: {self._input_dtype} {tuple(engine.get_tensor_shape(self._input_name))}"
            f" -> {self._output_dtype} {self._output_shape}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._ensure()
        if x.dtype != self._input_dtype:
            x = x.to(self._input_dtype)
        x = x.contiguous()
        if self._output is None or tuple(self._output.shape) != self._output_shape:
            self._output = torch.empty(self._output_shape, device=x.device,
                                       dtype=self._output_dtype)
        self._context.set_tensor_address(self._input_name, x.data_ptr())
        self._context.set_tensor_address(self._output_name, self._output.data_ptr())
        stream = torch.cuda.current_stream(x.device).cuda_stream
        self._context.execute_async_v3(stream)
        return self._output


def _network_flags(trt) -> int:
    """Explicit-batch flag for this TensorRT API (implicit batch was removed, and old
    bindings no longer expose ``NetworkDefinitionCreationFlag.EXPLICIT_BATCH``)."""
    explicit = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    return 0 if explicit is None else 1 << int(explicit)


def build_plan(onnx_path: str, plan_path: str, fp16: bool = True, tiling: str = "full",
               optimization_level: int = 5, disable_tf32: bool = False) -> str:
    """Build a plan from an ONNX file with the raw builder - the path that keeps the fusion.

    ``disable_tf32=True`` is the strict-fp32 contract (e.g. NAFNet): clear TensorRT's
    TF32 builder flag, and refuse to build if this TensorRT API cannot express it rather
    than silently leaving TF32 on.
    """
    levels = {"none": trt.TilingOptimizationLevel.NONE,
              "moderate": trt.TilingOptimizationLevel.MODERATE,
              "full": trt.TilingOptimizationLevel.FULL}
    builder = trt.Builder(_logger)
    network = builder.create_network(_network_flags(trt))
    parser = trt.OnnxParser(network, _logger)
    with open(onnx_path, "rb") as handle:
        if not parser.parse(handle.read()):
            for index in range(parser.num_errors):
                log(f"onnx parse: {parser.get_error(index)}")
            raise RuntimeError(f"raw TensorRT could not parse {onnx_path}")
    config = builder.create_builder_config()
    config.builder_optimization_level = optimization_level
    if disable_tf32:
        tf32_flag = getattr(trt.BuilderFlag, "TF32", None)
        clear_flag = getattr(config, "clear_flag", None)
        if tf32_flag is None or not callable(clear_flag):
            raise RuntimeError(
                "strict-fp32 raw TensorRT build requested disable_tf32=True but this "
                "TensorRT API exposes no BuilderFlag.TF32/BuilderConfig.clear_flag; "
                "refusing to build a plan with TF32 left enabled"
            )
        clear_flag(tf32_flag)
        log("TensorRT strict-fp32: cleared BuilderFlag.TF32 for the raw plan")
    if fp16:
        # TensorRT 11 no longer exposes BuilderFlag.FP16: precision is inferred from the
        # ONNX graph's tensor dtypes. Older bindings still need the flag explicitly.
        fp16_flag = getattr(trt.BuilderFlag, "FP16", None)
        if fp16_flag is None:
            log("TensorRT API has no BuilderFlag.FP16; precision follows the ONNX tensor dtypes")
        else:
            config.set_flag(fp16_flag)
    config.tiling_optimization_level = levels.get(tiling, trt.TilingOptimizationLevel.FULL)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("raw TensorRT build failed")
    with open(plan_path, "wb") as handle:
        handle.write(bytes(blob))
    return plan_path


def export_onnx(model: torch.nn.Module, example_inputs, onnx_path: str) -> str:
    """Export the module at one static shape - the shape the engine is for."""
    example = example_inputs[0] if isinstance(example_inputs, (tuple, list)) else example_inputs
    with torch.inference_mode():
        torch.onnx.export(model, example, onnx_path, opset_version=17,
                          input_names=["input"], output_names=["output"],
                          do_constant_folding=True, dynamo=False)
    return onnx_path
