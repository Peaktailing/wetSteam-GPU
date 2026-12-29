import sys, os
from array import array
def ld(p): a=array('d'); a.frombytes(open(p,'rb').read()); return a
P,G=sys.argv[1],sys.argv[2]
V=ld(G+'/V.c'); Ud=ld(G+'/UEqn.diag'); A7=ld(G+'/pEqn_c7_UEqn_A.c'); rAU7=ld(G+'/pEqn_c7_rAU.c')
print('V range', min(V), max(V))
print('golden UEqn.diag range', min(Ud), max(Ud), 'A c7', min(A7), max(A7), 'rAU7', min(rAU7), max(rAU7))
for i in [0, 1, 100, 1600, 20000]:
    print('cell %6d V=%.4e Ud=%.4e A7=%.4e rAU7=%.4e | diag/V=%.4e V/diag=%.4e 1/Ud=%.4e' % (i,V[i],Ud[i],A7[i],rAU7[i],Ud[i]/V[i],V[i]/Ud[i],1.0/Ud[i]))
def maxrel(x,y):
    s=max(abs(v) for v in y) or 1.0
    m=0; w=-1
    for i in range(min(len(x),len(y))):
        r=abs(x[i]-y[i])/(abs(y[i]) if abs(y[i])>1e-3*s else 1e-3*s)
        if r>m: m=r; w=i
    return m,w
print('rel c7_A vs Ud/V', maxrel(A7,[Ud[i]/V[i] for i in range(len(V))]))
print('rel c7_A vs V/Ud', maxrel(A7,[V[i]/Ud[i] for i in range(len(V))]))
print('rel rAU7 vs V/Ud', maxrel(rAU7,[V[i]/Ud[i] for i in range(len(V))]))
print('rel rAU7 vs 1/(Ud/V)', maxrel(rAU7,[V[i]/Ud[i] for i in range(len(V))]))
# our side
ud0=ld(P+'/o0_UEqn_diag.bin'); r0=ld(P+'/pg_c1_rAU_c.bin')
print('ours o0 diag', min(ud0), max(ud0), 'rAU c1', min(r0), max(r0))
for i in [0, 1, 100, 1600, 20000]:
    print('cell %6d our_diag=%.4e our_rAU=%.4e | V/our_diag=%.4e our_diag/V=%.4e | gold V/gold_diag_c1? ' % (i,ud0[i],r0[i],V[i]/ud0[i],ud0[i]/V[i]))
print('rel our_rAU vs V/our_diag', maxrel(r0,[V[i]/ud0[i] for i in range(len(V))]))
print('rel our_rAU vs our_diag/V', maxrel(r0,[ud0[i]/V[i] for i in range(len(V))]))
print('rel our_diag vs gold c1 A*? ', maxrel(ud0, A7))
print('rel our_diag vs V/gold_... skip')
