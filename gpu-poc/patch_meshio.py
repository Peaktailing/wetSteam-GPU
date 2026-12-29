import io, sys

p = '/home/hpcuser/ws/wsGpu/src/meshio.cpp'
s = open(p, encoding='utf-8').read()

old = (
'        i = findTok(t, "{", i);\n'
'        ++i;\n'
'        while (i < t.size() && t[i] != "}")\n'
'        {\n'
'            HPatch p;\n'
'            p.name = t[i++];\n'
'            WS_CHECK(t[i++] == "{", "expected \'{\' in patch");\n'
)

new = (
'        // OpenFOAM boundary dictionary is:  N ( name { ... } ... )\n'
'        i = findTok(t, "(", i);\n'
'        WS_CHECK(i != t.size(), "boundary: \'(\' not found");\n'
'        ++i;\n'
'        while (i < t.size() && t[i] != ")")\n'
'        {\n'
'            HPatch p;\n'
'            p.name = t[i++];\n'
'            WS_CHECK(t[i++] == "{", "expected \'{\' in patch");\n'
)

if old not in s:
    if new in s:
        print('already patched')
        sys.exit(0)
    print('ERROR: hunk not found')
    sys.exit(1)

open(p, 'w', encoding='utf-8').write(s.replace(old, new))
print('patched OK')
