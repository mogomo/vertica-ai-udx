import sys
from elftools.elf.elffile import ELFFile
from elftools.elf.gnuversions import GNUVerNeedSection
from elftools.elf.dynamic import DynamicSection
import re
for p in sys.argv[1:]:
    e=ELFFile(open(p,'rb')); print('==',p,e['e_machine'])
    for s in e.iter_sections():
        if isinstance(s,DynamicSection):
            for t in s.iter_tags():
                if t.entry.d_tag in('DT_NEEDED','DT_RUNPATH','DT_RPATH','DT_SONAME'): print('  ',t.entry.d_tag, getattr(t,'needed',None) or getattr(t,'soname',None) or getattr(t,'runpath',None) or getattr(t,'rpath',None))
        if isinstance(s,GNUVerNeedSection):
            for v,aux in s.iter_versions():
                names=[a.name for a in aux]
                key=lambda n:[int(x) for x in re.findall(r'\d+',n)]
                fam={}
                for n in names: fam.setdefault(n.rstrip('0123456789.'),[]).append(n)
                print('  need',v.name,{f:sorted(x,key=key)[-1] for f,x in fam.items()})
