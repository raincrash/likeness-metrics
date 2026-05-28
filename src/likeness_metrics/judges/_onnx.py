"""Run a small ONNX graph as a PyTorch module, so ONNX-only weights (insightface) work on any torch device,
in float64, with autograd.

Only the operators the judges need are supported; anything else raises at conversion. ``convert`` needs the
``onnx`` package (``likeness-metrics[arcface]``) once; the result is saved as a plain ``.pt`` file of tensors
and node descriptions and loads afterwards without ``onnx``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

SUPPORTED = {"Conv", "BatchNormalization", "PRelu", "Add", "Flatten", "Gemm"}


def convert(onnx_path: str | Path, out_path: str | Path) -> None:
    """ONNX file -> ``.pt`` with ``{"inputs", "outputs", "nodes", "tensors"}``."""
    try:
        import onnx  # noqa: PLC0415
        from onnx import numpy_helper  # noqa: PLC0415
    except ImportError as e:
        raise ImportError("converting ONNX weights needs: pip install 'likeness-metrics[arcface]'") from e
    g = onnx.load(str(onnx_path)).graph
    bad = {n.op_type for n in g.node} - SUPPORTED
    if bad:
        raise NotImplementedError(f"unsupported ONNX operators: {sorted(bad)}")
    tensors = {t.name: torch.from_numpy(numpy_helper.to_array(t).copy()) for t in g.initializer}
    nodes = [{"op": n.op_type, "inputs": list(n.input), "outputs": list(n.output),
              "attrs": {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}} for n in g.node]
    for n in nodes:  # attribute values to plain Python types, so the file loads with weights_only=True
        n["attrs"] = {k: v if isinstance(v, (int, float, str, bytes)) else [int(x) for x in v]
                      for k, v in n["attrs"].items()}
    inputs = [i.name for i in g.input if i.name not in tensors]
    torch.save({"inputs": inputs, "outputs": [o.name for o in g.output], "nodes": nodes, "tensors": tensors},
               str(out_path))


class OnnxModule(nn.Module):
    """A converted graph. ``forward(x)`` takes the graph's single input and returns its single output."""

    def __init__(self, converted: dict):
        super().__init__()
        self.nodes = converted["nodes"]
        self.input, self.output = converted["inputs"][0], converted["outputs"][0]
        self.names = {name: f"t{i}" for i, name in enumerate(converted["tensors"])}
        for name, t in converted["tensors"].items():
            self.register_buffer(self.names[name], t.float() if t.is_floating_point() else t)

    @classmethod
    def load(cls, path: str | Path) -> OnnxModule:
        return cls(torch.load(str(path), map_location="cpu", weights_only=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        env = {self.input: x}

        def get(name: str) -> torch.Tensor:
            return env[name] if name in env else getattr(self, self.names[name])

        for n in self.nodes:
            a, ins = n["attrs"], [get(i) for i in n["inputs"] if i]
            op = n["op"]
            if op == "Conv":
                pads = a.get("pads", [0, 0, 0, 0])
                if pads[:2] != pads[2:]:
                    raise NotImplementedError("asymmetric Conv padding")
                y = F.conv2d(ins[0], ins[1], ins[2] if len(ins) > 2 else None, stride=a.get("strides", 1),
                             padding=pads[:2], dilation=a.get("dilations", 1), groups=a.get("group", 1))
            elif op == "BatchNormalization":
                y = F.batch_norm(ins[0], ins[3], ins[4], ins[1], ins[2], False, 0.0, a.get("epsilon", 1e-5))
            elif op == "PRelu":
                slope = ins[1].reshape(-1, *([1] * (ins[0].ndim - 2))) if ins[1].ndim == 1 else ins[1]
                y = torch.where(ins[0] >= 0, ins[0], ins[0] * slope)
            elif op == "Add":
                y = ins[0] + ins[1]
            elif op == "Flatten":
                y = ins[0].flatten(a.get("axis", 1))
            else:  # Gemm
                m1 = ins[0].mT if a.get("transA", 0) else ins[0]
                m2 = ins[1].mT if a.get("transB", 0) else ins[1]
                y = a.get("alpha", 1.0) * (m1 @ m2)
                if len(ins) > 2:
                    y = y + a.get("beta", 1.0) * ins[2]
            env[n["outputs"][0]] = y
        return env[self.output]
