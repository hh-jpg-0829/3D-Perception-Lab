"""Launch the fixed author's rotated CUDA NMS kernel via Windows NVRTC and the CUDA driver."""
import ctypes as C
import re
from pathlib import Path

import numpy as np
import torch


def checked(code, operation):
    if code:
        raise RuntimeError(f"{operation} failed with CUDA/NVRTC status {code}")


class CompiledNMS:
    def __init__(self, original_source):
        library = Path(torch.__file__).parent / "lib/nvrtc64_120_0.dll"
        nvrtc = C.WinDLL(str(library))
        # NVRTC supplies math builtins. Leave all author device functions and
        # the kernel body unchanged. Only omit the C++ host launch wrappers.
        device = re.split(r"\nvoid\s+\w+Launcher\(", original_source, maxsplit=1)[0]
        device = device.replace("#include <stdio.h>", "").replace(
            "__global__ void nms_kernel(", 'extern "C" __global__ void nms_kernel(')
        program = C.c_void_p()
        checked(nvrtc.nvrtcCreateProgram(C.byref(program), device.encode(), b"iou.cu", 0, None, None), "create")
        major, minor = torch.cuda.get_device_capability()
        opts = (C.c_char_p * 2)(f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17")
        try:
            rc = nvrtc.nvrtcCompileProgram(program, 2, opts)
            if rc:
                size = C.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(program, C.byref(size))
                log = C.create_string_buffer(size.value)
                nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(log.value.decode(errors="replace"))
            size = C.c_size_t()
            checked(nvrtc.nvrtcGetCUBINSize(program, C.byref(size)), "cubin size")
            binary = C.create_string_buffer(size.value)
            checked(nvrtc.nvrtcGetCUBIN(program, binary), "cubin")
        finally:
            nvrtc.nvrtcDestroyProgram(C.byref(program))
        self.driver = C.WinDLL("nvcuda.dll")
        self.module, self.kernel = C.c_void_p(), C.c_void_p()
        checked(self.driver.cuModuleLoadData(C.byref(self.module), binary), "load cubin")
        checked(self.driver.cuModuleGetFunction(C.byref(self.kernel), self.module, b"nms_kernel"), "NMS symbol")
        self.last_mask = None

    def nms_gpu(self, boxes, scores, thresh, **kwargs):
        order = scores.sort(0, descending=True)[1]
        boxes = boxes[order].contiguous()
        n = len(boxes)
        width = (n + 63) // 64
        mask = torch.empty((n, width), dtype=torch.int64, device=boxes.device)
        values = (C.c_int(n), C.c_float(thresh), C.c_void_p(boxes.data_ptr()), C.c_void_p(mask.data_ptr()))
        params = (C.c_void_p * len(values))(*(C.addressof(x) for x in values))
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        checked(self.driver.cuLaunchKernel(self.kernel, width, width, 1, 64, 1, 1, 0, stream, params, None), "launch")
        bitsets = mask.cpu().numpy().view(np.uint64)
        suppressed = np.zeros(width, dtype=np.uint64)
        keep = []
        for i in range(n):
            col, bit = divmod(i, 64)
            if not int(suppressed[col]) & (1 << bit):
                keep.append(i)
                suppressed[col:] |= bitsets[i, col:]
        self.last_mask = (bitsets, keep)
        return order[keep], None

    def check_host_reduction(self):
        if self.last_mask is None:
            return 0
        mask, expected = self.last_mask
        neighbors = np.unpackbits(mask.view(np.uint8), axis=1, bitorder="little")[:, :len(mask)]
        alive = np.ones(len(neighbors), dtype=bool)
        selected = []
        for i in range(len(alive)):
            if alive[i]:
                selected.append(i)
                alive[i + 1:] &= ~neighbors[i, i + 1:].astype(bool)
        if selected != expected:
            raise ValueError("Packed and dense host NMS selections differ")
        return len(alive)
