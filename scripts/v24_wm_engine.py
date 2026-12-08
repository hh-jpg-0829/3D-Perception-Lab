"""Fixed-shape batch-one execution for local ONNX graphs and device-specific TensorRT 10 plans."""
import hashlib
import json
from pathlib import Path


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan_receipt(path):
    return Path(str(path) + ".json")


def _cuda_identity(torch, trt):
    if trt.__version__.split(".")[0] != "10" or not torch.cuda.is_available():
        raise RuntimeError("This runner requires TensorRT 10 and a visible CUDA device")
    device = torch.cuda.current_device()
    return dict(gpu=torch.cuda.get_device_name(device), sm=list(torch.cuda.get_device_capability(device)),
                tensorrt=trt.__version__, cuda=torch.version.cuda)


def build_engine(onnx_path, engine_path, precision):
    """Build a new plan locally; FP16 permits layer fallback and preserves graph I/O types."""
    import tensorrt as trt
    import torch

    onnx_path, engine_path = Path(onnx_path), Path(engine_path)
    if precision not in ("fp32", "fp16"):
        raise ValueError("Expected fp32 or fp16")
    receipt = plan_receipt(engine_path)
    if engine_path.exists() or receipt.exists():
        raise FileExistsError(engine_path)
    hardware = _cuda_identity(torch, trt)
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, log)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("TensorRT parse failed: " + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    plan = builder.build_serialized_network(net, config)
    if not plan:
        raise RuntimeError("TensorRT could not build the fixed-shape network")
    with engine_path.open("xb") as stream:
        stream.write(bytes(plan))
    record = dict(hardware=hardware, precision=precision, onnx_sha256=file_hash(onnx_path),
                  engine_sha256=file_hash(engine_path), workspace_bytes=1 << 30, tf32=False)
    with receipt.open("x", encoding="utf8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    return record


def _check_names(actual, expected):
    if len(expected) != len(set(expected)) or set(actual) != set(expected):
        raise ValueError(f"Graph names differ: expected {list(expected)}, got {list(actual)}")


def _check_tensor(tensor, shape, dtype, name):
    if tuple(tensor.shape) != tuple(shape) or tensor.dtype != dtype:
        raise ValueError(f"{name} requires {tuple(shape)} {dtype}, got {tuple(tensor.shape)} {tensor.dtype}")


def load_backend(path, *, backend, input_names, output_names, device):
    """Return a named-tensor callable. ORT uses host I/O, TensorRT uses the current CUDA stream."""
    import torch

    path = Path(path)
    device = torch.device(device)
    if backend not in ("ort-cpu", "ort-cuda", "tensorrt"):
        raise ValueError(f"Unknown backend {backend}")
    if (backend == "ort-cpu") != (device.type == "cpu") or device.type not in ("cpu", "cuda"):
        raise ValueError("Backend and requested device differ")
    if device.type == "cuda" and device.index not in (None, torch.cuda.current_device()):
        raise ValueError("Select the matching current CUDA device first")
    input_names, output_names = tuple(input_names), tuple(output_names)
    if backend != "tensorrt":
        import onnxruntime as ort

        provider = "CUDAExecutionProvider" if backend == "ort-cuda" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"Missing {provider}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        providers = [provider]
        if backend == "ort-cuda":
            providers = [(provider, {"device_id": torch.cuda.current_device()})]
        session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        session.disable_fallback()
        if session.get_providers()[0] != provider:
            raise RuntimeError("ORT did not initialize the requested provider")
        specs = {v.name: v for v in session.get_inputs()}
        _check_names(specs, input_names)
        _check_names([v.name for v in session.get_outputs()], output_names)
        dtypes = {"tensor(float)": torch.float32, "tensor(float16)": torch.float16,
                  "tensor(bool)": torch.bool, "tensor(uint8)": torch.uint8,
                  "tensor(int32)": torch.int32, "tensor(int64)": torch.int64}

        def predict(inputs):
            _check_names(inputs, input_names)
            feed = {}
            for name, spec in specs.items():
                value = inputs[name]
                _check_tensor(value, spec.shape, dtypes[spec.type], name)
                feed[name] = value.detach().cpu().contiguous().numpy()
            arrays = session.run(list(output_names), feed)
            return {k: torch.from_numpy(a).to(device) for k, a in zip(output_names, arrays, strict=True)}
        return predict

    import tensorrt as trt

    receipt = json.loads(plan_receipt(path).read_bytes())
    if receipt["hardware"] != _cuda_identity(torch, trt) or receipt["engine_sha256"] != file_hash(path):
        raise ValueError("Plan hardware, runtime version or SHA-256 differs from the build")
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise RuntimeError("Failed to deserialize the TensorRT engine")
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    _check_names([k for k in names if engine.get_tensor_mode(k) == trt.TensorIOMode.INPUT], input_names)
    _check_names([k for k in names if engine.get_tensor_mode(k) == trt.TensorIOMode.OUTPUT], output_names)
    dtypes = {trt.float32: torch.float32, trt.float16: torch.float16, trt.bool: torch.bool,
              trt.uint8: torch.uint8, trt.int32: torch.int32, trt.int64: torch.int64}
    specs = {k: (tuple(engine.get_tensor_shape(k)), dtypes[engine.get_tensor_dtype(k)]) for k in names}
    if any(min(shape, default=1) <= 0 for shape, _ in specs.values()):
        raise ValueError("This adapter only supports fixed positive graph I/O dimensions")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("TensorRT could not create an execution context")

    def predict(inputs):
        # PyTorch owns all buffers; the CLI invokes this context serially on one CUDA stream.
        owners = (logger, runtime, engine)
        _check_names(inputs, input_names)
        inputs_cuda = {}
        for k in input_names:
            _check_tensor(inputs[k], *specs[k], k)
            inputs_cuda[k] = inputs[k].to(device).contiguous()
        outputs = {k: torch.empty(specs[k][0], dtype=specs[k][1], device=device) for k in output_names}
        stream = torch.cuda.current_stream(device)
        for k, tensor in (*inputs_cuda.items(), *outputs.items()):
            if not context.set_tensor_address(k, tensor.data_ptr()):
                raise RuntimeError(f"Failed to bind {k} for TensorRT execution")
            tensor.record_stream(stream)
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT inference failed")
        return outputs
    return predict
