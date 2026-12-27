"""Test A, step 2: int8 and shareable variants of the ONNX models. Usage: variants.py MODELS_DIR OUT_DIR"""
import os, sys, subprocess
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

models, out = map(os.path.abspath, sys.argv[1:3])
os.makedirs(out, exist_ok=True)
for m in ("paraphrase-multilingual-MiniLM-L12-v2", "multilingual-e5-small", "granite-embedding-97m-multilingual-r2",
          "mmarco-mMiniLMv2-L12-H384-v1", "multilingual-reranker-small"):
    src = f"{models}/{m}/onnx/model.onnx"
    g = onnx.load(src)
    types = {}
    for i in g.graph.initializer:
        types[onnx.TensorProto.DataType.Name(i.data_type)] = types.get(onnx.TensorProto.DataType.Name(i.data_type), 0) + 1
    print(m, "opset", [(o.domain, o.version) for o in g.opset_import], "initializers", types, "in", [i.name for i in g.graph.input], "out", [o.name for o in g.graph.output], flush=True)
    # int8 = MatMul and Gather (word table); per tensor and per channel weights
    for tag, kw in (("int8", dict(per_channel=False)), ("int8pc", dict(per_channel=True))):
        dst = f"{out}/{m}.{tag}.onnx"
        if not os.path.exists(dst):
            quantize_dynamic(src, dst, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm", "Gather"], **kw)
        print(" ", tag, os.path.getsize(dst) // 1000000, "MB", flush=True)
    if m.startswith("paraphrase"):   # shareable forms, for the memory test
        for tag, s in (("fp32", src), ("int8", f"{out}/{m}.int8.onnx")):
            d = f"{out}/{m}.{tag}.ext"
            os.makedirs(d, exist_ok=True)
            onnx.save_model(onnx.load(s), f"{d}/model.onnx", save_as_external_data=True, all_tensors_to_one_file=True, location="weights.bin", size_threshold=1024)
            w = f"{out}/{m}.{tag}.ortdir"
            os.makedirs(w, exist_ok=True)
            if not os.path.exists(f"{w}/model.onnx"):
                os.symlink(s, f"{w}/model.onnx")
            r = subprocess.run([sys.executable, "-m", "onnxruntime.tools.convert_onnx_models_to_ort", w, "--optimization_style", "Fixed"], capture_output=True, text=True)
            print("  ort format", tag, r.returncode, [(f, os.path.getsize(f"{w}/{f}") // 1000000) for f in sorted(os.listdir(w))], r.stderr[-300:] if r.returncode else "", flush=True)
print("DONE")
