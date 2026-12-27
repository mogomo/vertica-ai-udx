"""int8 (dynamic) versions of the exported model. Usage: int8.py FP32/model.onnx OUT_DIR all|matmul
all: MatMul, Gemm and the word table. matmul: the word table and the classification head stay fp32. Per channel, weights in a second file."""
import os, sys
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
src, out, mode = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
g = onnx.load(src, load_external_data=False).graph
head = [n.name for n in g.node if n.op_type in ("MatMul", "Gemm")][-2:]
print("nodes", len(g.node), "MatMul/Gemm", sum(n.op_type in ("MatMul", "Gemm") for n in g.node), "head", head)
quantize_dynamic(src, f"{out}/model.onnx", weight_type=QuantType.QInt8, per_channel=True, use_external_data_format=True,
                 op_types_to_quantize=["MatMul", "Gemm", "Gather"] if mode == "all" else ["MatMul", "Gemm"], nodes_to_exclude=[] if mode == "all" else head,
                 extra_options={"MatMulConstBOnly": True})
print({x: round(os.path.getsize(f"{out}/{x}") / 1e6, 1) for x in sorted(os.listdir(out))}); print("DONE")
