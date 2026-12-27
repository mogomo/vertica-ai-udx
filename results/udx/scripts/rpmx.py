import sys,os,lzma,gzip,io
from compression import zstd
src,dst=sys.argv[1:]
d=open(src,'rb').read()
for magic,op in ((b'\xfd7zXZ\x00',lzma.decompress),(b'\x28\xb5\x2f\xfd',zstd.decompress),(b'\x1f\x8b\x08',gzip.decompress)):
    i=d.find(magic)
    if i>0:
        try: c=op(d[i:]); break
        except Exception as e: print(e)
p=0; os.makedirs(dst,exist_ok=True)
while True:
    h=c[p:p+110]; assert h[:6]==b'070701'
    n=[int(h[6+8*k:14+8*k],16) for k in range(13)]
    size,ns=n[6],n[11]; name=c[p+110:p+110+ns-1].decode(); p=(p+110+ns+3)&~3
    if name=='TRAILER!!!': break
    b=os.path.basename(name)
    if size and (b.startswith('libstdc++.so') or b in('libc.so.6','libc-2.28.so','libm-2.28.so','libm.so.6')) and n[1]&0o170000==0o100000: open(os.path.join(dst,b),'wb').write(c[p:p+size])
    p=(p+size+3)&~3
