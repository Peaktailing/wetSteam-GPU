import os, array
def L(p):
    a=array.array('d')
    with open(p,'rb') as f: a.fromfile(f, os.path.getsize(p)//8)
    return a
c=7840
pairs=[('results/probe2/o0_EEqn_pre_diag.bin','ref/dump_perouter/o1_EEqn.diag'),
       ('results/probe2/o0_EEqn_diag.bin','ref/dump_perouter/o1_EEqn.diag'),
       ('results/probe2/o0_EEqn_pre_source.bin','ref/dump_perouter/o1_EEqn.source'),
       ('results/probe2/o0_EEqn_source.bin','ref/dump_perouter/o1_EEqn.source'),
       ('results/probe2/o0_Es_tmpN.bin',None),('results/probe2/o0_Es_tmpN2.bin',None),
       ('results/probe2/mesh_vol.bin','ref/dump_perouter/o0_V.c')]
for a,b in pairs:
    if not os.path.exists(a): continue
    x=L(a); print(os.path.basename(a),'7840=%.6e'%x[c],'max=%.3e'%max(x))
    if b and os.path.exists(b):
        y=L(b); print('  ref',os.path.basename(b),'7840=%.6e'%y[c],'max=%.3e'%max(y))
u=L('results/probe2/o0_UEqn_U_c.bin'); print('U7840',[u[3*c+k] for k in range(3)])
UH=L('results/probe2/o0_UEqn_U_b.bin'); print('Ub range',min(UH),max(UH),'absmax',max(abs(v) for v in UH))
for f in ['o0_he.c','o0_rho.c','o0_p.c']:
    q='ref/dump_perouter/'+f
    if os.path.exists(q):
        x=L(q); print(f,'7840=%.6e'%x[c], 'range %.3e..%.3e'%(min(x),max(x)))
v=L('results/probe2/mesh_vol.bin'); print('V7840',v[c],'Vmin',min(v),'Vmax',max(v))
