import onnx,sys,os
from onnx.external_data_helper import convert_model_to_external_data
src,dst=sys.argv[1:]
os.makedirs(dst,exist_ok=True)
m=onnx.load(src)
for i in sorted(m.graph.initializer,key=lambda i:-len(i.raw_data))[:4]: print(i.name,list(i.dims),onnx.TensorProto.DataType.Name(i.data_type),len(i.raw_data))
for f in('model.onnx','model.onnx.data'):
    if os.path.exists(dst+'/'+f): os.remove(dst+'/'+f)
convert_model_to_external_data(m,all_tensors_to_one_file=True,location='model.onnx.data',size_threshold=1024)
onnx.save(m,dst+'/model.onnx'); print(os.listdir(dst),[os.path.getsize(dst+'/'+f) for f in os.listdir(dst)])
