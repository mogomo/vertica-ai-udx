# every symbol version libonnxruntime needs must be defined by the EL8/EL9 libraries
import glob
from elftools.elf.elffile import ELFFile
from elftools.elf.gnuversions import GNUVerNeedSection,GNUVerDefSection
def need(p):
    r={}
    for s in ELFFile(open(p,'rb')).iter_sections():
        if isinstance(s,GNUVerNeedSection):
            for v,aux in s.iter_versions(): r[v.name]={a.name for a in aux}
    return r
def defs(p):
    r=set()
    if open(p,'rb').read(4)!=b'\x7fELF': return r
    for s in ELFFile(open(p,'rb')).iter_sections():
        if isinstance(s,GNUVerDefSection):
            for v,aux in s.iter_versions(): r.add(next(iter(aux)).name)
    return r
for arch,d in(('x86_64','x64'),('aarch64','aarch64')):
    n=need(f'dl/ort-{d}/lib/libonnxruntime.so.1.32.0')
    for el in(8,9):
        for so,pat in(('libc.so.6','glibc.d/libc[.-]*'),('libm.so.6','glibc.d/libm[.-]*'),('libstdc++.so.6','libstdc++.d/libstdc++.so.6.0.??')):
            f=glob.glob(f'dl/el/el{el}-{arch}-{pat}'); D=set().union(*map(defs,f))
            print(f'EL{el} {arch} {so}: needs {len(n[so])} versions, missing {sorted(n[so]-D)}')
