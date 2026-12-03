"""Exact singular SU(4) Grassmannian example, including every system size and character."""
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, prod

PAIRS=list(combinations(range(4),2))
DZ=[(1 if i<2 else -1)+(1 if j<2 else -1) for i,j in PAIRS]


def plucker(a,b):
    return [a[i]*b[j]-a[j]*b[i] for i,j in PAIRS]


def action(g,v):
    # Four Pauli bits: two flips and two signs. Overall signs disappear in exterior degree two.
    flip,mask=g&3,g>>2
    out=[0]*6
    for (i,j),c in zip(PAIRS,v):
        sign=(-1)**(((i&mask).bit_count()+(j&mask).bit_count())%2)
        a,b=i^flip,j^flip
        if a>b:a,b,sign=b,a,-sign
        out[PAIRS.index((a,b))]=sign*c
    return out


def dpauli(g,v):
    flip,mask=g&3,g>>2
    out=[0]*6
    for (i,j),c in zip(PAIRS,v):
        for a,b,sgn in ((i^flip,j,(-1)**((i&mask).bit_count()%2)),
                        (i,j^flip,(-1)**((j&mask).bit_count()%2))):
            if a==b:continue
            if a>b:a,b,sgn=b,a,-sgn
            out[PAIRS.index((a,b))]+=sgn*c
    return out


def moments(v, observable=8):
    norm=sum(x*x for x in v)
    result=[]
    for g in range(16):
        u=action(g,v);row=[]
        for _ in range(3):
            row.append(Q(sum(x*y for x,y in zip(v,u)),norm))
            u=dpauli(observable,u)
        result.append(row)
    return result


def expectation(data,N,character):
    top=bottom=Q(0)
    for g,(w,h,h2) in enumerate(data):
        sign=(-1)**((character&g).bit_count()%2)
        bottom+=sign*w**N
        val=N*h2*w**(N-1)
        if N>=2:val+=N*(N-1)*h*h*w**(N-2)
        top+=sign*val
    assert bottom>=0
    return top/bottom if bottom else None


def direct_tensor_check(v, data):
    """Independent small-size observable: explicitly project each tensor amplitude."""
    images=[action(g,v) for g in range(16)]
    for n in (2,3):
        coordinates=list(product(range(6),repeat=n))
        matrix=[[prod(line[a] for a in ix) for line in images] for ix in coordinates]
        for character in range(16):
            signs=[(-1)**((g&character).bit_count()%2) for g in range(16)]
            amplitudes=[sum(a*b for a,b in zip(row,signs)) for row in matrix]
            denominator=sum(a*a for a in amplitudes)
            numerator=sum(a*a*sum(DZ[b] for b in ix)**2 for a,ix in zip(amplitudes,coordinates))
            assert (Q(numerator,denominator) if denominator else None)==expectation(data,n,character)


def multiplicities(cap):
    # Sym^N(wedge^2 C^4) splits into its traceless part V_(N omega_2)
    # and the invariant quadratic form times Sym^(N-2). Each group element is an involution.
    trace=[]
    for g in range(16):
        tr=sum(action(g,[int(i==j) for i in range(6)])[j] for j in range(6))
        pos,neg=(6+tr)//2,(6-tr)//2
        coeff=[1]+[0]*cap
        for sign in [1]*pos+[-1]*neg:
            for k in range(1,cap+1):coeff[k]+=sign*coeff[k-1]
        trace.append([v-(coeff[k-2] if k>=2 else 0) for k,v in enumerate(coeff)])
    dims=[]
    for n in range(cap+1):
        ranks=[]
        for character in range(16):
            k=sum((-1)**((character&g).bit_count()%2)*trace[g][n] for g in range(16))
            assert k>=0 and k%16==0
            ranks.append(k//16)
        assert sum(ranks)==comb(n+5,5)-(comb(n+3,5) if n>=2 else 0)
        dims.append(ranks)
    return dims


def certify():
    vectors=[plucker(*pair) for pair in (
        ([1,2,-1,0],[2,0,1,1]),([2,-1,1,2],[1,2,0,-1]),
        ([1,0,3,-1],[2,-1,0,2]),([2,1,1,-1],[1,3,-2,1]),
        ([2,-1,-3,1],[1,1,2,2]),([3,1,2,-2],[0,2,1,1]))]
    data=[moments(v) for v in vectors]
    for j in (0,1):direct_tensor_check(vectors[j],data[j])
    print("Explicit projected tensors agree at N=2 and 3 (two vectors, all 16 characters).")
    # For each vector <D_Z^2>_N/N² = h²+(h2-h²)/N.
    # Select a pair and a threshold such that the change after projecting
    # onto *every* character is strictly smaller than their separation.
    certificates=[]
    for i,j in combinations(range(len(data)),2):
        x,y=data[i],data[j]
        c=max(abs(row[0]) for t in (x,y) for row in t[1:])
        a,b=x[0][1:] ; u,v=y[0][1:]
        leading=abs(a*a-u*u); sub=abs(b-a*a-v+u*u)
        if c>=1 or not leading:continue
        for N in range(2,400):
            if 15*c**N>=1:continue
            err=120*(c**(N-2)+c**N)/(1-15*c**N)
            if leading-sub/N>err:
                certificates.append((N,i,j,c,leading,sub))
                break
    N,i,j,c,leading,sub=min(certificates)
    print(f"Uniform all-character certificate for N >= {N}: vectors {i},{j}; "
          f"overlap <= {c}; leading separation {leading}, subleading bound {sub}/N.")
    count=0; other={}
    for n,ranks in enumerate(multiplicities(N-1)):
        for character,rank in enumerate(ranks):
            if rank<2:continue
            values={expectation(t,n,character) for t in data}
            values.discard(None)
            if len(values)<2:
                for obs in range(1,16):
                    if obs not in other:other[obs]=[moments(v,obs) for v in vectors]
                    vals={expectation(t,n,character) for t in other[obs]}
                    vals.discard(None)
                    if len(vals)>=2:break
                else:raise AssertionError((n,character,rank))
            count+=1
    print(f"Separately verified {count} earlier nontrivial code sectors by exact arithmetic.")
    print("Every sector that encodes a qubit on this ray has collective detection distance 2.")


if __name__=='__main__':
    certify()
