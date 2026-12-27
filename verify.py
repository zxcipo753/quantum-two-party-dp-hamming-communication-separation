#!/usr/bin/env python3
"""Finite falsification tests for the protocol. Run with python3, assertions enabled."""
from fractions import Fraction as Q
from itertools import product, combinations
from math import comb, pi, ceil, floor, isqrt
import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O to enable the checks")


def distance(x, y):
    return bin(x ^ y).count('1')


def sanitizer():
    # exp(eps)=3. Both directed inequalities for neighboring raw words.
    pairs = edges = 0
    for n in range(1, 6):
        words = range(2**n)
        w = [[3**(n-distance(x, a)) for a in words] for x in words]
        for x in words:
            assert sum(w[x]) == 4**n
            for i in range(n):
                ratios = {Q(q, r) for q, r in zip(w[x], w[x ^ (1 << i)])}
                assert ratios == {Q(3), Q(1,3)}
                edges += 1
        for x,y in product(words, repeat=2):
            m1 = m2 = 0
            for a,b in product(words, repeat=2):
                signsum = n-2*distance(a,b)
                mass = w[x][a]*w[y][b]
                m1 += signsum*mass
                m2 += signsum**2*mass
            mean = Q(m1, 16**n)
            var = Q(m2, 16**n)-mean**2
            assert mean == Q(n-2*distance(x,y),4)
            assert var == Q(15*n,16)
            pairs += 1
    print(f"PASS exact sanitizer likelihoods and moments: {edges} directed edges, {pairs} input pairs")


def random_assignment():
    # Average over the complete public assignment space for fixed k-bit inputs.
    # Only the difference mask matters. Check the atom counts of weighted draws.
    cases = 0
    for c in [(0,2,7), (3,1,0,2), (5,5,5,5)]:
        W = sum(c)
        sigma2 = sum(i*i for i in c)
        for k in range(1,6):
            for mask in range(1<<k):
                p = Q(distance(mask,0),k)
                hist = {}
                for assignment in product(range(k), repeat=len(c)):
                    D = sum(w*((mask>>j)&1) for j,w in zip(assignment,c))
                    hist[D] = hist.get(D,0)+1
                assert sum(hist.values()) == k**len(c)
                assert sum(Q(m*D,k**len(c)) for D,m in hist.items()) == W*p
                assert sum(Q(m,k**len(c))*(D-W*p)**2 for D,m in hist.items()) == p*(1-p)*sigma2
                cases += 1
    print(f"PASS weighted assignment expectation and variance: {cases} mask and weight cases")


def weighted_reports():
    # Enumerate error laws directly for the independent report products.
    # Condition on arbitrary suffix pairs, including unequal ones.
    cases = 0
    for weights in [(0,1),(3,0,4),(9,4,1,1)]:
        n = len(weights)
        def dist(mask, w):
            return sum(a for i,a in enumerate(w) if mask & (1<<i))
        for mask in range(1<<n):
            true = dist(mask,weights)
            for k in range(1,n+1):
                fixed = dist(mask>>k, weights[k:])
                assert true-fixed == dist(mask,weights[:k])
            errors = []
            for noise in range(1<<n):
                h = distance(noise,0)
                p = Q(3**h*5**(n-h),8**n)  # mismatch of two 1/4 flips
                out = 4*dist(mask^noise,weights)-Q(3,2)*sum(weights)
                errors.append((p,out-true))
            assert sum(p*z for p,z in errors)==0
            assert sum(p*z*z for p,z in errors)==Q(15,4)*sum(w*w for w in weights)
            cases+=1
    print(f"PASS exact weighted report moments and suffix shifts: {cases} difference masks")


def corrected_vector():
    # Rational check on a cycle with nonuniform diagonal, all signs through n=7.
    # Solve B v = -kappa (F - mu I) 1 on zero-mean vectors by summing differences.
    checked = 0
    for n in range(1, 8):
        k = Q(1, 1024)
        for signs in product((-1,1), repeat=n):
            mu = Q(sum(signs), n)
            increments = [Q(0)]
            for f in signs[:-1]:
                increments.append(increments[-1]+2*k*(f-mu))
            shift = sum(increments)/n
            v = [Q(0)]
            for d in increments[1:]:
                v.append(v[-1]+d-shift)
            avg = sum(v)/n
            v = [z-avg for z in v]
            for t in {-1, 0, 1, mu, mu + Q(1, 10**12)}:
                for i, f in enumerate(signs):
                    bv = v[i]-(v[i-1]+v[(i+1)%n])/2
                    assert k*(f-t) + bv == k*(mu-t)
                assert sum(v) == 0
                checked += 1
    print(f"PASS exact spectral witness on cycles: {checked} cases, including equality and near ties")


def spectrum():
    # Deliberately irregular test matrices. No spectral assumption inferred from sampling.
    rng = np.random.default_rng(17)
    total = 0
    worst = 0.
    for n in range(2,9):
        u = np.ones(n)/np.sqrt(n)
        e = np.r_[u, np.zeros(n)]
        P = sum(np.eye(n)[rng.permutation(n)] for _ in range(7))/7
        B = np.eye(n)-(P+P.T)/2
        gap = np.linalg.eigvalsh(B)[1]
        assert gap > 1e-4
        k = gap/32
        for signs in product((-1,1),repeat=n):
            mu = sum(signs)/n
            for t in [-1.,-.4,0.,mu,mu+1e-5,.9,1.]:
                H = np.block([[k*(np.diag(signs)-t*np.eye(n)),B],[B,np.zeros_like(B)]])
                val, vec = np.linalg.eigh(H)
                weights = (e@vec)**2
                target = k*(mu-t)
                bad = (np.abs(val-target) > abs(target)/2 + 1e-12)
                p = weights[bad].sum()
                worst = max(worst,p)
                assert p <= 9*(k/gap)**2+1e-10
                total += 1
    print(f"PASS numerical spectral concentration: {total} tests, largest outside mass {worst:.8f}")


def purification_factor():
    # For rows of coefficients, the right marginal is the transpose of W*W.
    # Test (4) using the positive part, on complex noncommuting right marginals.
    rng = np.random.default_rng(538)
    ambiguous = 0
    for n in [2, 3, 5]:
        for _ in range(12):
            a,b = [rng.normal(size=(n+1,n))+1j*rng.normal(size=(n+1,n)) for _ in range(2)]
            a /= np.linalg.norm(a)
            b /= np.linalg.norm(b)
            d = a.conj().T@a - 3*b.conj().T@b
            val, vec = np.linalg.eigh(d)
            delta = val.clip(min=0).sum()
            if delta>1e-9:
                ambiguous += 1
            extra = np.diag(np.sqrt(val.clip(min=0)))@vec.conj().T
            extended = np.vstack([np.sqrt(3)*b,extra])
            contraction = a@np.linalg.pinv(extended)
            assert np.linalg.norm(contraction,2) <= 1+1e-10
            L = np.sqrt(3)*contraction[:,:n+1]
            assert np.linalg.norm(a-L@b)**2 <= delta+1e-10
    assert ambiguous >= 5
    print(f"PASS noisy purification: 36 complex tests, {ambiguous} with positive slack")


def dense_lower_bound():
    # Two honest parties send purifications' right halves. Each output can be
    # taken constant. A Bob-only diagonal observable also tests one-sided risk.
    # The labels are controls in the two coherent honest implementations.
    rng = np.random.default_rng(771)
    sigmas = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])
    L = 1+np.sqrt(3)
    def local(n, delta):
        N = 1 << n
        d = 2+N
        a = np.zeros((N,3,d),dtype=complex)
        for x in range(N):
            h = rng.normal(size=3)
            h *= .46/np.linalg.norm(h)
            rho = (np.eye(2)+sum(f*s for f,s in zip(h,sigmas)))/2
            vals, vec = np.linalg.eigh(rho)
            a[x,:2,:2] = (vec*np.sqrt(vals*(1-delta)))@vec.conj().T
            a[x,2,2+x] = np.sqrt(delta)
        def gram(x):
            return a[x].conj().T@a[x]
        assert np.linalg.norm(gram(0)@gram(1)-gram(1)@gram(0)) > 1e-5
        D = []
        Fs = []
        signs = []
        for i in range(n):
            F = np.zeros((N*3,N*3),dtype=complex)
            for x in range(N):
                y = x ^ (1<<i)
                slack = np.linalg.eigvalsh(gram(x)-3*gram(y)).clip(min=0).sum()
                assert abs(slack-delta)<1e-10
                block = a[x]@np.linalg.pinv(a[y])
                assert np.linalg.norm(block,2)<=np.sqrt(3)+1e-10
                F[3*x:3*x+3,3*y:3*y+3] = block
            f = np.kron(F,np.eye(d))
            X = np.repeat([1-2*((x>>i)&1) for x in range(N)],3*d)
            D.append(.5*X[:,None]*(np.eye(len(f))-f))
            signs.append(X)
            Fs.append(f)
        return a, np.array(signs), np.array(Fs), np.vstack(D)

    def low(A):
        u,s,_ = np.linalg.svd(A,full_matrices=False)
        high = u[:,s>L]
        P = np.eye(len(A))-high@high.conj().T
        assert np.linalg.norm(P@A,2)<=L+1e-9
        return P

    for n, delta in [(2,0.),(2,2.**-24),(3,2.**-24)]:
        assert n*delta <= (64*L**2)**-2
        a, X, F, A = local(n,delta)
        b, Y, G, B = local(n,delta)
        # Labs are ordered (x, purification of a, received b), (y, purification of b, received a).
        psi = np.einsum('xur,yvs->xusyvr',a,b).reshape((A.shape[1],B.shape[1]))/(1<<n)
        m = len(psi)
        assert abs(np.linalg.norm(psi)-1)<1e-10
        P,Qp = low(A),low(B)
        for f in F:
            assert abs(np.linalg.norm(psi-f@psi)-np.sqrt(delta))<1e-9
        for g in G:
            assert abs(np.linalg.norm(psi-psi@g.T)-np.sqrt(delta))<1e-9
        v = (psi[None,:,:]*Y[:,None,:]).reshape(n*m,m)/np.sqrt(n)
        w = np.kron(np.eye(n),psi)/np.sqrt(n)
        assert np.linalg.norm(v@B.T-w)<=np.sqrt(n*delta)/2+1e-10
        assert np.linalg.norm(P@w@Qp.T)**2 >= .5-1e-10
        assert np.linalg.norm(P@v) >= 1/(2*L)
        S = X.T@Y
        theta = 1/(4*L*np.sqrt(n))
        U = np.exp(1j*theta*S)
        for i in range(n):
            pair = np.outer(X[i],Y[i])
            rhs = (1j*np.sin(theta)*Y[i][None,:]*np.exp(1j*theta*(S-pair))*psi
                  +.5*X[i][:,None]*np.exp(1j*theta*(S-2*pair))*(psi-F[i]@psi))
            assert np.linalg.norm(A[i*m:(i+1)*m]@(U*psi)-rhs)<1e-10
        for T in [np.zeros(m),rng.uniform(-n,n,size=m)]:
            diff = (U-np.exp(1j*theta*T))*psi
            l1 = (abs(psi)**2*abs(S-T)).sum()/2
            assert np.linalg.norm(diff)**2 <= 4*theta*l1+1e-10
            assert L*np.linalg.norm(diff)+1e-10 >= np.linalg.norm(P@A@diff)
            bound = np.sqrt(n)*np.sin(theta)*(np.linalg.norm(P@v)-theta*np.sqrt(n-1))-np.sqrt(n*delta)
            assert np.linalg.norm(P@A@diff)+1e-10>=bound>=1/(64*L**2)
        # Nonuniform, sparse and nearly single-coordinate weights. Construct
        # each exponential from the product of the one-coordinate phases.
        for c in [np.arange(1,n+1),np.eye(n)[0],np.geomspace(1e-6,1.,n)]:
            scale = np.linalg.norm(c)
            angle = 1/(4*L*scale)
            sines = np.sin(angle*c)
            amp = np.linalg.norm(sines)
            alpha = sines/amp
            vw = (psi[None,:,:]*Y[:,None,:]*alpha[:,None,None]).reshape(n*m,m)
            ww = np.kron(np.diag(alpha),psi)
            assert np.linalg.norm(vw@B.T-ww) <= np.sqrt(n*delta)/2+1e-10
            assert np.linalg.norm(P@ww@Qp.T)**2 >= .5-1e-10
            assert np.linalg.norm(P@vw) >= 1/(2*L)
            terms = c[:,None,None]*X[:,:,None]*Y[:,None,:]
            phase = np.prod(np.exp(1j*angle*terms),axis=0)
            for i in range(n):
                rem = np.delete(terms,i,axis=0).sum(axis=0)
                assert abs(np.linalg.norm(rem*psi)**2-(scale**2-c[i]**2))<1e-9
                rest = np.exp(1j*angle*rem)
                target = (1j*sines[i]*Y[i][None,:]*rest*psi
                          +.5*X[i][:,None]*rest*np.exp(-1j*angle*terms[i])*(psi-F[i]@psi))
                assert np.linalg.norm(target-A[i*m:(i+1)*m]@(phase*psi))<1e-10
            diff = (phase-1)*psi
            lower = amp*(np.linalg.norm(P@vw)-angle*scale)-np.sqrt(n*delta)
            assert np.linalg.norm(P@A@diff)+1e-10 >= lower >= 1/(64*L**2)
            assert np.linalg.norm(diff) >= 1/(64*L**3)
    print("PASS weighted stacks and phases: 9 small examples including zero coordinates")
    print("PASS two-laboratory lower bound: complex noncommuting states, pure and leaky, two outputs each")


def large_singular_directions():
    # In the Walsh basis, perfect bit flips give D_i|S> = 1_{i in S}|S-i>.
    # D*D has eigenvalue |S|. Check a cut that actually removes directions.
    n = 8
    M = 2
    sizes = [bin(S).count('1') for S in range(1<<n)]
    assert max(sizes)>M**2
    assert sum(1 for d in sizes if d>M**2)==93
    # Y_i psi has the singleton Walsh label, hence the useful column survives.
    assert all(sizes[1<<i] == 1 <= M**2 for i in range(n))
    # Build the derivative stack in the original label basis and transform
    # only its domain. This tests the cut on an actual matrix and vector.
    N = 1<<n
    ids = np.arange(N)
    walsh = np.array([[(-1)**sizes[x & y] for y in ids] for x in ids])/np.sqrt(N)
    D = np.vstack([.5*(1-2*((ids>>i)&1))[:,None]*
                   (np.eye(N)-np.eye(N)[ids^(1<<i)]) for i in range(n)])
    columns = D@walsh
    assert np.allclose(columns.T@columns,np.diag(sizes))
    high = np.array(sizes)>M*M
    cut = columns[:,high]/np.sqrt(np.array(sizes)[high])
    kept = columns-cut@(cut.T@columns)
    assert np.linalg.norm(kept[:,high])<1e-10
    assert np.max(np.linalg.norm(kept,axis=0))<=M+1e-10
    assert np.linalg.norm(kept[:,[1<<i for i in range(n)]]-
                          np.kron(np.eye(n),walsh[:,0:1]))<1e-10
    print("PASS Walsh cutoff: 93 high singular directions, all singleton columns retained")



def walk_and_readout():
    # Simulate instructions on TWO separate address registers, including outside
    # the correlated subspace. The instruction preparation is a Householder map.
    rng = np.random.default_rng(304)
    kappa = 1/1024
    cases = 0
    for m in [1,2,3,5]:
        perms = [rng.permutation(m) for _ in range(64)]
        inverses = [np.argsort(p) for p in perms]
        for size in range(1,m//2+1):
            for subset in combinations(range(m),size):
                crossing = sum(p[i] not in subset for p in perms for i in subset)
                assert crossing >= 16*size
        W = sum(np.eye(m)[p]+np.eye(m)[q] for p,q in zip(perms,inverses))/128
        lap = np.eye(m)-W
        if m>1:
            assert np.linalg.eigvalsh(lap)[1] >= 1/32
        for tau in [-.6, 0., .75]:
            a,b = 1-2*rng.integers(0,2,(2,m))
            K = np.block([[kappa*(np.diag(a*b)-tau*np.eye(m)),lap],[lap,np.zeros_like(lap)]])
            coefficients = [kappa/2,kappa/2,-kappa*tau/2,-kappa*tau/2,1]+[-1/128]*128
            rest = 4-sum(map(abs,coefficients))
            weights = np.sqrt(np.abs(coefficients+[rest/2,-rest/2])/4)
            assert abs(weights@weights-1)<1e-12
            hh = -weights.copy()
            hh[0]+=1
            hh /= np.linalg.norm(hh)
            def prep(state):
                z = state.reshape(len(weights),-1)
                return (z-2*hh[:,None]*(hh@z)[None,:]).reshape(state.shape)
            def select(state):
                out = np.empty_like(state)
                phase = a[:,None]*b[None,:]
                out[0:2] = state[0:2]*phase[None,None,:,:,None]
                out[2:4] = (1 if tau<=0 else -1)*state[2:4]
                out[[1,3],1] *= -1
                out[4] = state[4,::-1]
                pp = state[5:133].reshape(64,2,2,m,m,-1)
                qq = out[5:133].reshape(64,2,2,m,m,-1)
                idx = np.arange(64)[:,None,None]
                for j,ps in enumerate([inverses,perms]):
                    r = np.array(ps)
                    t = pp[:,j,::-1].transpose(0,2,3,1,4)
                    qq[:,1-j] = -t[idx,r[:,:,None],r[:,None,:]].transpose(0,3,1,2,4)
                out[-2]=state[-2]
                out[-1]=-state[-1]
                return out
            def U(x):
                return prep(select(prep(x)))
            def walk(x):
                z = U(x)
                z[1:]*=-1
                return z
            test = rng.normal(size=(135,2,m,m,1))+1j*rng.normal(size=(135,2,m,m,1))
            assert np.max(np.abs(U(U(test))-test))<1e-10
            basis = np.zeros((135,2,m,m,2*m))
            for i in range(2*m):
                basis[0,i//m,i%m,i%m,i]=1.
            coded = basis.reshape(-1,2*m)
            columns = U(basis).reshape(-1,2*m)
            assert np.max(np.abs(coded.T@columns - K/4))<1e-11
            assert np.max(np.abs(columns.T@columns - np.eye(2*m)))<1e-11
            e = np.r_[np.ones(m)/np.sqrt(m),np.zeros(m)]
            N = 37
            x = (coded@e).reshape((135,2,m,m,1))
            history = []
            for j in range(N):
                history.append(x.reshape(-1))
                x = walk(x)
            direct = (np.abs(np.fft.fft(history,axis=0)/N)**2).sum(axis=1)
            values,vecs = np.linalg.eigh(K/4)
            # Phase weights are 1/2 each in the two-dimensional real walk.
            pred = np.zeros(N)
            for val,weight in zip(values,(vecs.T@e)**2):
                angle = np.arccos(val)
                for sign in [-1,1]:
                    amp = np.exp(1j*sign*angle*np.arange(N))
                    pred += .5*weight*abs(np.fft.fft(amp)/N)**2
            assert abs(direct.sum()-1)<1e-10
            assert np.max(np.abs(pred-direct))<1e-10
            cases+=1
    print(f"PASS distributed walk: {cases} circuits, all 135 instructions, two addresses and Fourier distributions")


def tail_and_intervals():
    # Check all majority schedules and exact first-loss expectations through 60 stages.
    assert Q(9,1024)+Q(1,14)<Q(1,8)
    beta = Q(5,8)
    total = Q(1)
    for ell in range(1,61):
        k = 4*ell+5
        prob = sum(comb(k,h)*7**(k-h) for h in range((k+1)//2,k+1))
        assert Q(prob,8**k) <= Q(1,4**ell)
        total += 2*(Q(1,4)/beta)**ell
        assert total < Q(7,3)
    # At the true grid cost, directly evaluate near-grid probabilities for extreme phases.
    for r in [1.,.625,.01,1e-6]:
        N = ceil(1024*pi*1024/r)
        for angle in [0.,1e-7,.13,pi/2-1e-8,pi/2,pi,2*pi-1e-10]:
            u = N*angle/(2*pi)
            frac = u-floor(u)
            offsets = np.arange(-7,9)-frac
            offsets = offsets[abs(offsets)<8]
            mass = np.sum((np.sinc(offsets)/np.sinc(offsets/N))**2)
            assert 1-1/14 <= mass <= 1+1e-9
    print("PASS interval and Fourier tails: 60 exact schedules and 28 phase settings")


def finite_reductions():
    cases = 0
    # Exercise integer rounding and padding in the Gap-Hamming and parity reductions.
    for n in [1,2,5,63,64,97,4096,8193,65537,2**26,10**14]:
        for a in {Q(0),Q(1,7),Q(n,64),Q(n,65),Q(isqrt(n)+1)}:
            if a > Q(n,64):
                continue
            L=max(1,ceil(6*a))
            k=n//L
            assert k>=1 and L*k<=n and 2*a/L<=Q(1,3)
            if a*a>=n:
                k=floor((Q(n,12)/a)**2)
                L=n//k
                assert 4<=k<=n and L*k<=n and L*L*k>=36*a*a
            cases+=1
    print(f"PASS exact reduction checks: {cases} lengths and error budgets")



def one_bit_common():
    # Exact per-input loss and both observers' complete transcript ratios.
    for lam in [Q(1),Q(3,2),Q(3),Q(23)]:
        target = (1-((lam-1)/(lam+1))**2)/2
        def mass(x,y,a,b):
            return (lam if x==a else 1)*(lam if y==b else 1)/(1+lam)**2
        for x,y in product(range(2),repeat=2):
            loss=0
            for a,b in product(range(2),repeat=2):
                p=mass(x,y,a,b)
                assert p<=lam*mass(1-x,y,a,b)
                assert p<=lam*mass(x,1-y,a,b)
                loss+=p*((a^b)!=(x^y))
            assert loss==target
    print("PASS exact one-bit protocol: 4 privacy parameters, every input and every transcript")


def seed_test():
    # GF(16) using x^4+x+1. Four points, five positions, t=2.
    def mul(a,b):
        c=0
        for _ in range(4):
            if b&1:
                c ^= a
            b >>= 1
            a <<= 1
            if a&16:
                a ^= 19
        return c
    lists = [[mul(u,j)^v for j in range(4)] for u,v in product(range(16),repeat=2)]
    for i,j in combinations(range(4),2):
        assert len({(z[i],z[j]) for z in lists})==256
    for signs in product((-1,1),repeat=5):
        mean=Q(sum(signs),5)
        values = [Q(sum(signs[j%5] for j in z),4) for z in lists]
        center=sum(values)/256
        assert abs(center-mean)<=Q(5,16)
        assert sum((v-center)**2 for v in values)/256<=(Q(1,4))
    print("PASS exact pairwise sampling: 256 seeds, 32 sign lists, all coordinate pairs")


def falsify_index_independence():
    # For a pure-private pair of independent reports, the conditional index
    # of v may have off-diagonal entries even though its marginal is uniform.
    joint = [((x,y),Q((3 if x==1 else 1)*(3 if y==1 else 1),64))
             for x,y in product([-1,1],repeat=2)]
    event = sum(w for _,w in joint)
    offdiag = sum(x*y*w for (x,y),w in joint)/(2*event)
    assert event==Q(1,4) and offdiag==Q(1,8)
    print("PASS negative control: conditional index off-diagonal is 1/8, not zero")


if __name__ == "__main__":
    sanitizer()
    weighted_reports()
    random_assignment()
    corrected_vector()
    spectrum()
    purification_factor()
    dense_lower_bound()
    large_singular_directions()
    walk_and_readout()
    tail_and_intervals()
    finite_reductions()
    one_bit_common()
    seed_test()
    falsify_index_independence()
