#!/usr/bin/env python3
# Adds REF_PER_OUTER env support to refdump probe (per-outer file prefix o<rdOuter>_).
import os, shutil, sys
p = os.path.expanduser('~/ws/wsGpu/refdump/wetSteamFoamRefDump/refdump.C')
s = open(p).read()
old = '''    std::string full(const std::string& name)
    {
        return dir() + "/" + name;
    }'''
new = '''    std::string full(const std::string& name)
    {
        const char* po = std::getenv("REF_PER_OUTER");
        if (po && *po)
        {
            return dir() + "/o" + std::to_string(rdOuter) + "_" + name;
        }
        return dir() + "/" + name;
    }'''
if new in s:
    print('already patched')
elif old in s:
    if not os.path.exists(p + '.bak_orig'):
        shutil.copy2(p, p + '.bak_orig')
    s = s.replace(old, new, 1)
    open(p, 'w').write(s)
    print('patched', p)
else:
    print('ANCHOR NOT FOUND'); sys.exit(1)
