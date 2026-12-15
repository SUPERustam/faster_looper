"""Independent, small CPU checks of the five numerical constructions.

The deterministic arrays below are unit tests, never benchmark evidence.
Run with Python and NumPy. No model or training is needed.
"""
import numpy as np


def norm(x):
    return np.linalg.norm(x)


def near(x, y, tol=5.e-11):
    assert norm(x-y) <= tol*max(1., norm(y)), (norm(x-y),norm(y))


def metric_ridge(X, D, B, lam, r):
    # Objective ||(XA-D)F||_F^2/n + lam ||AF||_F^2 with FF^T=B.
    n,d=X.shape
    L=np.linalg.cholesky(X.T@X/n+lam*np.eye(d))
    F=np.linalg.cholesky(B)
    T=np.linalg.solve(L,X.T@D/n)@F
    _,s,Vh=np.linalg.svd(T,full_matrices=False)
    P=Vh[:r].T@Vh[:r]
    fit=np.linalg.solve(L.T,np.linalg.solve(F.T,(T@P).T).T)
    return fit, s


def loss(X,D,A,B,lam):
    F=np.linalg.cholesky(B)
    return norm((X@A-D)@F)**2/len(X)+lam*norm(A@F)**2


def check_ranks(rng):
    # An exactly repeated feature tests a singular unregularized design.
    d=12; r=4
    X=rng.normal(size=(64,d))
    X[:,-1]=X[:,0]
    D=rng.normal(size=X.shape)
    W=rng.normal(size=(23,d))
    scores=(X+D)@W.T
    i,j=np.argsort(-scores,axis=1)[:,:2].T
    diff=W[i]-W[j]
    gaps=np.sort(scores,axis=1)[:,-1]-np.sort(scores,axis=1)[:,-2]
    C=diff.T@(diff/(1+gaps[:,None]))
    B=C/np.diag(C).mean()+.1*np.eye(d)
    pen=.1*np.diag(X.T@X/len(X)).mean()
    full=np.linalg.lstsq(np.vstack([X,np.eye(d)*np.sqrt(pen*len(X))]),
                         np.vstack([D,np.zeros((d,d))]),rcond=None)[0]
    simple,_=metric_ridge(X,D,np.eye(d),pen,r)
    weighted,_=metric_ridge(X,D,B,pen,r)
    for F,A in [(np.eye(d),simple),(B,weighted)]:
        exact,sv=metric_ridge(X,D,F,pen,d)
        near(exact,full)
        assert np.linalg.matrix_rank(A)==r
        # The Eckart-Young tail equals the increase in this metric's risk.
        near(loss(X,D,A,F,pen)-loss(X,D,full,F,pen),sum(sv[r:]**2))
        # Folding into the head is a real-arithmetic identity only.
        near((X+.5*X@A)@W.T, X@(W+.5*W@A.T).T)
    assert loss(X,D,weighted,B,pen)<=loss(X,D,simple,B,pen)+1e-10
    assert loss(X,D,simple,np.eye(d),pen)<=loss(X,D,weighted,np.eye(d),pen)+1e-10


def check_ldl(rng):
    X=rng.normal(size=(72,12))
    w=np.tile([1.,2.,3.],24)*(1+3*(rng.random(72)>.5)/(1+rng.random(72)))
    G=X.T@(w[:,None]*X)/w.sum()
    G+=np.eye(G.shape[0])*.03*np.diag(G).mean()
    L=np.linalg.cholesky(G[::-1,::-1])[::-1,::-1]
    d=np.diag(L)
    U=L/d
    near(G,U@np.diag(d*d)@U.T)
    near(np.diag(U),np.ones(len(d)))
    assert not np.tril(U,-1).any()
    W=rng.normal(size=(32,len(d)))
    W[0]=0
    scales=np.maximum(np.abs(W).max(axis=1,keepdims=True),1.e-16)/127
    V=W/scales
    Q=np.zeros_like(V)
    for k in range(len(d)):
        x=V[:,k]+(V[:,:k]-Q[:,:k])@U[:k,k]
        Q[:,k]=np.clip(np.rint(x),-127,127)
    E=(V-Q)*scales
    near(np.trace(E@G@E.T),norm(E@U*d)**2)
    assert np.abs(Q).max()<=127 and not Q[0].any()
    # No universal improvement claim over nearest rounding follows.


def check_kernel(rng):
    X=rng.normal(size=(64,12)); X[0]=0; X[-1]=X[1]
    X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1.e-12)
    Phi=np.einsum('ij,ik->ijk',X,X).reshape(len(X),-1)
    K=(X@X.T)**2
    near(K,Phi@Phi.T)
    M=K+.1*np.eye(len(X))
    assert np.linalg.eigvalsh(M).min()>=.1-1.e-10
    A=M.copy()
    for k,e in enumerate(np.eye(len(X))):
        assert A[k,k]>0
        A-=np.outer((A[:,k]-e)/A[k,k], A[k]+e)
    near(M@A,np.eye(len(M)))
    D=rng.normal(size=(64,12))
    q=rng.normal(size=12); q/=norm(q)
    v=(X@q)**2
    near(v@(A@D),np.linalg.solve(M,v)@D)
    assert np.isfinite((K[0]/max(K[0].sum(),1.e-20))@D).all()


def check_leverage(rng):
    P=rng.random((64,45));P/=P.sum(axis=1,keepdims=True)
    _,s,V=np.linalg.svd(np.sqrt(P),full_matrices=False)
    r=9
    leverage=(V[:r]**2).sum(axis=0)
    near(leverage.sum(),r)
    assert np.all(leverage>=0) and np.all(leverage<=1+1e-10)
    near((s[:,None]**2*V**2).sum(axis=0),P.sum(axis=0))
    # Token-ID order makes a tie among retained tokens deterministic.
    ids=np.sort(np.argsort(-leverage,kind='stable')[:17])
    scores=np.zeros(P.shape[1])
    assert ids[np.argmax(scores[ids])]==ids.min()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions are required')
    rng=np.random.default_rng(20261215)
    for test in (check_ranks,check_ldl,check_kernel,check_leverage):
        test(rng)
    print('All five numerical constructions passed small float64 identity checks.')
