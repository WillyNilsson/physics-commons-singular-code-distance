"""Eventual distance for phase-character codes on fixed highest-weight rays (exact matrices)."""
from itertools import product
from sympy import Float, Matrix, QQ, default_sort_key, eye, kronecker_product, zeros


def cartan_component(generators, highest, group, copies, is_zero):
    """Construct the cyclic component in W**tensor(copies), then restrict exact matrices."""
    dim=highest.rows
    whole=dim**copies
    lifted=[]
    for X in generators:
        lifted.append(sum((kronecker_product(eye(dim**i),X,eye(dim**(copies-i-1)))
                           for i in range(copies)),zeros(whole)))
    column=highest
    for _ in range(1,copies):column=kronecker_product(column,highest)
    basis=column
    while True:
        candidates=basis.row_join(Matrix.hstack(*(X*basis for X in lifted)))
        columns=candidates.rref(iszerofunc=is_zero)[1]
        if len(columns)==basis.cols:break
        basis=candidates[:,list(columns)]
    rows=list(basis.T.rref(iszerofunc=is_zero)[1])
    inverse=basis[rows,:].inv(iszerofunc=is_zero)

    def restrict(A):
        rep=inverse*(A*basis)[rows,:]
        assert all(is_zero(x) for x in A*basis-basis*rep)
        return rep

    finite=[]
    for g in group:
        op=g
        for _ in range(1,copies):op=kronecker_product(op,g)
        restricted=restrict(op)
        finite.append((restricted,restricted.inv(iszerofunc=is_zero)))
    return [restrict(A) for A in lifted],finite,basis


def zero_test(generators,highest,group):
    entries={x for m in [*generators,highest,*group] for x in m}
    entries.update(x.conjugate() for x in tuple(entries))
    if any(x.has(Float) or x.is_algebraic is not True for x in entries):
        raise ValueError("Supply exact algebraic entries.")
    extensions=sorted((x for x in entries if not x.is_Rational),key=default_sort_key)
    field=QQ.algebraic_field(*extensions) if extensions else QQ
    def is_zero(x):
        known=x.is_zero
        return known if known is not None else field.from_sympy(x)==field.zero
    return is_zero


def eventual_distance(generators, highest, group):
    """Input is an exact algebraic presentation, with group listing every element of its image.

    The generators span the represented complex Lie algebra, the orbit of the
    highest vector is positive-dimensional, and the group normalizes the error filtration.
    The guaranteed degree ceiling is the group order. Runtime can be exponential.
    """
    is_zero=zero_test(generators,highest,group)
    levels={}
    for degree in range(1,len(group)+1):
        for copies in range(1,degree+1):
            if copies not in levels:
                levels[copies]=cartan_component(generators,highest,group,copies,is_zero)
            reps,conjugators,_=levels[copies]
            identity=eye(reps[0].rows)
            for word in product(range(len(reps)),repeat=degree):
                W=identity
                for letter in word:W=W*reps[letter]
                total=sum((g*W*inv for g,inv in conjugators),zeros(W.rows))
                if any(not is_zero(x) for x in total-total[0,0]*identity):
                    return degree,copies,word
    raise ArithmeticError("No nonconstant invariant; check the input hypotheses.")


def classical_distance(generators,highest,group):
    """Find a varying homogeneous invariant on the moment orbit; base coordinates orthonormal."""
    is_zero=zero_test(generators,highest,group)
    for degree in range(1,len(group)+1):
        _,conjugators,basis=cartan_component(generators,highest,group,degree,is_zero)
        left=(basis.H*basis).inv(iszerofunc=is_zero)*basis.H
        identity=eye(basis.cols)
        # Permuting tensor factors has no effect on the diagonal coherent symbol.
        from itertools import combinations_with_replacement
        for word in combinations_with_replacement(range(len(generators)),degree):
            operator=generators[word[0]]
            for j in word[1:]:operator=kronecker_product(operator,generators[j])
            compressed=left*operator*basis
            total=sum((g*compressed*inv for g,inv in conjugators),zeros(basis.cols))
            if any(not is_zero(x) for x in total-total[0,0]*identity):
                return degree,word
    raise ArithmeticError("No nonconstant invariant; check the input hypotheses.")


if __name__=="__main__":
    from sympy import I, diag
    X=Matrix([[0,1],[1,0]])
    Z=diag(1,-1)
    Y=I*X*Z
    # Q8 is irreducible on the base spinor; its spin-one component splits.
    group=[sign*g for g in (eye(2),I*X,I*Y,I*Z) for sign in (-1,1)]
    result=eventual_distance([X,Y,Z],Matrix([1,0]),group)
    assert result[:2]==(2,2)
    assert classical_distance([X,Y,Z],Matrix([1,0]),group)[0]==2
    print("Quaternion spin example: degree 2; first nonscalar witness at two copies.")

    from check_su4 import PAIRS,action,dpauli
    columns=eye(6)
    def operator(f,g):
        return Matrix.hstack(*(Matrix(f(g,list(columns.col(j)))) for j in range(6)))
    finite=[operator(action,g) for g in range(16)]
    lie=[operator(dpauli,g) for g in range(1,16)]
    assert len({tuple(M) for M in finite})==16
    assert all(finite[i]*finite[j]==finite[i^j] for i in range(16) for j in range(16))
    result=eventual_distance(lie,columns.col(PAIRS.index((0,1))),finite)
    assert result[:2]==(2,1)
    assert classical_distance(lie,columns.col(PAIRS.index((0,1))),finite)[0]==2
    print("SU(4) exterior-square example: eventual distance 2 from a one-copy full-space witness.")

    # A nonrectangular singular ray: the SU(4) adjoint, highest vector E_14.
    # The complex traceless matrices are spanned by the 15 nonidentity Pauli operators.
    matrices=[kronecker_product(X**((j>>1)&1)*Z**((j>>3)&1),
                                X**(j&1)*Z**((j>>2)&1)) for j in range(16)]
    basis=matrices[1:]
    def coords(Y):return Matrix([(B.H*Y).trace()/4 for B in basis])
    adjoint=[Matrix.hstack(*(coords(H*Y-Y*H) for Y in basis)) for H in basis]
    subgroup=[Matrix.hstack(*(coords(g*Y*g.H) for Y in basis)) for g in matrices]
    highest=coords(eye(4).col(0)*eye(4).row(3))
    result=eventual_distance(adjoint,highest,subgroup)
    assert result[:2]==(2,1)
    print("SU(4) singular adjoint ray: eventual distance 2 from a one-copy full-space witness.")
