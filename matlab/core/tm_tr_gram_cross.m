function [U, K, C] = tm_tr_gram_cross(X, cores, q, Tpre)
% Exact mode-q tensor-ring Gram matrix K = B_q*B_q' and cross-product C = X_[q]*B_q'
% without explicitly forming the huge complementary subchain matrix B_q.
% Optional 4th argument Tpre = permute(X, [q, q+1:N, 1:q-1]) avoids repeated tensor transposes.
N = numel(cores);
Aq = cores{q};
[rq, Iq, rq1] = size(Aq);
U = reshape(permute(Aq, [2, 3, 1]), Iq, rq1 * rq);
ids = [q+1:N, 1:q-1];
m = numel(ids);

% 1. Exact Gram matrix K = B_q * B_q' via Kronecker transfer chain
E = [];
for j = 1:m
    Gk = cores{ids(j)};
    [rL, Ik, rR] = size(Gk);
    M = reshape(permute(Gk, [2, 1, 3]), Ik, rL * rR);
    W = M' * M;
    W = reshape(W, rL, rR, rL, rR);
    Ek = reshape(permute(W, [1, 3, 2, 4]), rL * rL, rR * rR);
    if j == 1
        E = Ek;
    else
        E = E * Ek;
    end
end
E = reshape(E, rq1, rq1, rq, rq);
K = reshape(permute(E, [1, 3, 2, 4]), rq1 * rq, rq1 * rq);
K = 0.5 * (K + K');

% 2. Exact cross-product C = X_[q] * B_q' via sequential mode contraction
sz = size(X);
if numel(sz) < N, sz(end+1:N) = 1; end
totalElems = prod(sz);
rFirstL = size(cores{ids(1)}, 1);
rFirstR = size(cores{ids(1)}, 3);
rLastL  = size(cores{ids(m)}, 1);
rLastR  = size(cores{ids(m)}, 3);
costLeft  = (totalElems / sz(ids(1))) * rFirstL * rFirstR;
costRight = (totalElems / sz(ids(m))) * rLastL * rLastR;

if nargin >= 4 && ~isempty(Tpre)
    T = Tpre;
else
    T = permute(X, [q, ids]);
end
dims = sz(ids);

if costLeft <= costRight
    G1 = cores{ids(1)};
    [r0, I1, r1] = size(G1);
    remElems = prod(dims(2:m));
    Tmat = reshape(permute(reshape(T, Iq, I1, remElems), [1, 3, 2]), Iq * remElems, I1);
    Gmat = reshape(permute(G1, [2, 1, 3]), I1, r0 * r1);
    Z = reshape(Tmat * Gmat, Iq, remElems, r0, r1);
    Z = reshape(permute(Z, [1, 3, 4, 2]), Iq * r0, r1, remElems);
    rPrev = r1;
    for j = 2:m
        Gj = cores{ids(j)};
        [~, Ij, rNext] = size(Gj);
        remElems = prod(dims(j+1:m));
        Z = reshape(Z, Iq * r0, rPrev, Ij, remElems);
        Zmat = reshape(permute(Z, [1, 4, 2, 3]), Iq * r0 * remElems, rPrev * Ij);
        Z = reshape(Zmat * reshape(Gj, rPrev * Ij, rNext), Iq * r0, remElems, rNext);
        Z = permute(Z, [1, 3, 2]);
        rPrev = rNext;
    end
    C = reshape(Z, Iq, rq1 * rq);
else
    Gm = cores{ids(m)};
    [rPrev, Im, rEnd] = size(Gm);
    remElems = prod(dims(1:m-1));
    Tmat = reshape(T, Iq * remElems, Im);
    Gmat = reshape(permute(Gm, [2, 1, 3]), Im, rPrev * rEnd);
    Z = reshape(Tmat * Gmat, Iq, remElems, rPrev, rEnd);
    Z = reshape(permute(Z, [1, 4, 2, 3]), Iq * rEnd, remElems, rPrev);
    for j = m-1:-1:1
        Gj = cores{ids(j)};
        [rL, Ij, rR] = size(Gj);
        remElems = prod(dims(1:j-1));
        Zmat = reshape(Z, Iq * rEnd * remElems, Ij * rR);
        Gmat = reshape(permute(Gj, [2, 3, 1]), Ij * rR, rL);
        Z = reshape(Zmat * Gmat, Iq * rEnd, remElems, rL);
    end
    Z = reshape(Z, Iq, rEnd, rq1);
    C = reshape(permute(Z, [1, 3, 2]), Iq, rq1 * rq);
end
end
