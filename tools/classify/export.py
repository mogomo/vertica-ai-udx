"""GLiNER2, classification path only: encoder + classification head to ONNX, one text per call.

Usage: export.py MODEL_DIR OUT_DIR
Inputs:  input_ids int64 [1, tokens], label_positions int64 [categories] (index of the [L] token of each category)
Output:  scores float [categories], before softmax. The largest one is the answer.
Weights go to a second file, OUT_DIR/model.onnx.data. Span, count and extraction parts are left out.
"""
import os, sys
import torch
from gliner2 import AutoExtractor

model_dir, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
m = AutoExtractor.from_pretrained(model_dir, map_location="cpu").eval().float()
print(type(m).__name__, type(m.encoder).__name__, m.encoder.config._attn_implementation, flush=True)


class Classify(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.encoder, self.classifier = m.encoder, m.classifier

    def forward(self, input_ids, label_positions):
        h = self.encoder(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).last_hidden_state
        return self.classifier(h[0, label_positions]).squeeze(-1)


w = Classify(m).eval()
ids = torch.randint(5, 250000, (1, 47))
pos = torch.tensor([4, 9, 13, 21, 30])
with torch.inference_mode():
    ref = w(ids, pos)
f = f"{out}/model.onnx"
kw = dict(input_names=["input_ids", "label_positions"], output_names=["scores"])
if os.environ.get("LEGACY"):
    torch.onnx.export(w, (ids, pos), f, dynamo=False, opset_version=17, dynamic_axes={"input_ids": {1: "tokens"}, "label_positions": {0: "categories"}, "scores": {0: "categories"}}, **kw)
else:
    T, K = torch.export.Dim("tokens", min=2, max=8192), torch.export.Dim("categories", min=2, max=1024)
    torch.onnx.export(w, (ids, pos), f, dynamo=True, external_data=True, opset_version=18, dynamic_shapes={"input_ids": {1: T}, "label_positions": {0: K}}, **kw)
import onnxruntime as ort
import numpy as np
s = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
print("inputs", [(i.name, i.shape) for i in s.get_inputs()], "outputs", [(o.name, o.shape) for o in s.get_outputs()])
for n, k in ((47, 5), (8, 2), (300, 12), (900, 30)):       # other shapes than the one used for the export; 900 is past the relative position limit
    i = torch.randint(5, 250000, (1, n)); p = torch.arange(1, k + 1)
    with torch.inference_mode():
        a = w(i, p).numpy()
    b = s.run(None, {"input_ids": i.numpy(), "label_positions": p.numpy()})[0]
    print("tokens", n, "categories", k, "largest difference", float(np.abs(a - b).max()), "score range", float(a.min()), float(a.max()), flush=True)
print("files", {x: os.path.getsize(f"{out}/{x}") // 10**6 for x in os.listdir(out)})
print("DONE")
