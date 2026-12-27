import sys,re
from elftools.elf.elffile import ELFFile
from elftools.elf.gnuversions import GNUVerDefSection
for p in sys.argv[1:]:
    if open(p,'rb').read(4)!=b'\x7fELF': continue
    e=ELFFile(open(p,'rb')); fam={}
    for s in e.iter_sections():
        if isinstance(s,GNUVerDefSection):
            for v,aux in s.iter_versions():
                n=next(iter(aux)).name; fam.setdefault(n.rstrip('0123456789.'),[]).append(n)
    print(p,{f:sorted(x,key=lambda n:[int(q) for q in re.findall(r'\d+',n)])[-1] for f,x in fam.items() if f in('GLIBC_','GLIBCXX_','CXXABI_')})
