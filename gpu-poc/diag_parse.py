import sys

path = sys.argv[1]
s = open(path, encoding='utf-8').read()
t = []
i = 0
while i < len(s):
    c = s[i]
    if c == '/' and i + 1 < len(s) and s[i+1] == '/':
        while i < len(s) and s[i] != '\n':
            i += 1
        continue
    if c.isspace():
        i += 1
        continue
    if c in '(){};':
        t.append(c); i += 1; continue
    j = i
    while j < len(s) and not s[j].isspace() and s[j] not in '(){};':
        j += 1
    t.append(s[i:j]); i = j

def find(key, frm=0):
    for x in range(frm, len(t)):
        if t[x] == key:
            return x
    return len(t)

b = find('boundaryField')
print('boundaryField idx', b)
i = find('{', b)
i += 1

def parse_value(i):
    if t[i] == 'uniform':
        i += 1; v = [float(t[i])]; i += 1; return v, i
    assert t[i] == 'nonuniform', t[i]
    i += 1
    listtok = t[i]; i += 1
    n = int(t[i]); i += 1
    assert t[i] == '(', t[i]
    i += 1
    v = []
    for _ in range(n):
        v.append(float(t[i])); i += 1
    assert t[i] == ')', t[i]
    i += 1
    return v, i

while i < len(t) and t[i] != '}':
    name = t[i]; i += 1
    assert t[i] == '{', (name, t[i])
    i += 1
    kind = ''
    valsize = None
    while i < len(t) and t[i] != '}':
        key = t[i]; i += 1
        if key in ('type',):
            kind = t[i]; i += 1
        elif key in ('value', 'inletValue'):
            v, i = parse_value(i)
            if key == 'value':
                valsize = len(v)
        elif key == 'inGroups':
            # skip List<word> 1(wall);
            while i < len(t) and t[i] != ';':
                i += 1
            i += 1
        else:
            while i < len(t) and t[i] != ';':
                i += 1
            i += 1
    i += 1
    print(f'patch={name:16s} kind={kind:20s} value_size={valsize}')
