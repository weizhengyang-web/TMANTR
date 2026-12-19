function [node, S] = agrntr_fast(Y, r, k, c, islocal, lambda, alpha, gamma)
% Mathematically faithful, accelerated implementation of official AGRNTR
% using the following computational shortcuts:
%   1. Exact mode-q TR Gram & cross-product via tm_tr_gram_cross (no explicit Z_neq).
%   2. Exact Eq. (12) trace reconstruction error (no explicit N-way reconstruction).
%   3. Sparse O(n*k*c) local distance evaluation + sparse Laplacian bottom-c eigensolve
%      (dense eig for n <= 400; sparse shift-invert eigs for n > 400 with dense fallback).
%
% Keeps the exact objective, update rules, tolerances (Tol=1e-4, MaxIter=100,
% t_inner=20, NITER=30, islocal=1) and random initialization order of AGRNTR_official.

MaxIter = 100;
Tol = 1e-4;
t_inner = 20;
NITER = 30;
if nargin < 5 || isempty(islocal), islocal = 1; end
islocal = 1; % matches AGRNTR_official line 10

sz = size(Y);
d = numel(sz);
num = sz(d);
r = r(:)';

% Exact same initialization order as AGRNTR_official
node = cell(d, 1);
for q = 1:d-1
    node{q} = rand(r(q), sz(q), r(q+1));
end
node{d} = rand(r(d), sz(d), r(1));

% Precompute cyclic mode-q permutations once for tm_tr_gram_cross
Xperm = cell(d, 1);
for q = 1:d
    Xperm{q} = permute(Y, [q:d, 1:q-1]);
end
normY2 = sum(Y(:).^2);

% Initial k-NN graph (same as AGRNTR_official, vectorized + sparse)
Xmat = reshape(Y, [], num)'; % num x feat
sqX = sum(Xmat.^2, 2);
distX = max(sqX + sqX' - 2 * (Xmat * Xmat'), 0);
[distX1, idx0] = sort(distX, 2, 'ascend');
ii = repmat((1:num)', 1, k + 1);
jj = idx0(:, 2:k+2);
di = distX1(:, 2:k+2);
den0 = k * di(:, k+1) - sum(di(:, 1:k), 2) + eps;
vv = (di(:, k+1) - di) ./ den0;
vv(vv > 10) = 1;
S = sparse(ii(:), jj(:), vv(:), num, num);
S = 0.5 * (S + S');
Dvec = full(sum(S, 2));

sum_err = zeros(1, MaxIter);
for iter = 1:MaxIter
    for q = 1:d
        rL = r(q);
        rR = r(mod(q, d) + 1);
        % Mode-2 unfolding + exact Gram & cross-product matching AGRNTR_official
        [A, BBT, YBT] = tm_tr_gram_cross(Y, node, q, Xperm{q});
        if q < d
            for tt = 1:t_inner
                A = A .* (YBT ./ max(eps, A * BBT));
            end
        else
            for tt = 1:t_inner
                A = A .* ((YBT + alpha * (S * A)) ./ max(eps, A * BBT + alpha * (Dvec .* A)));
            end
        end
        node{q} = permute(reshape(A, [sz(q), rR, rL]), [3, 1, 2]);
    end

    % Exact reconstruction error ||X_[d] - A * B||_F^2 using final mode-d YBT, BBT
    err1 = max(0, normY2 - 2 * sum(sum(A .* YBT)) + sum(sum(A .* (A * BBT))));
    sum_err(iter) = err1;

    % Update adaptive graph S and spectral embedding F (exact match to update.m)
    [~, S] = update_fast(A', c, k, gamma, lambda, alpha, islocal, NITER);
    Dvec = full(sum(S, 2));

    if iter > 1 && abs(sum_err(iter - 1) - sum_err(iter)) <= Tol
        break;
    end
end
end

function [F, A] = update_fast(X, c, k, r, lambda, beta, islocal, NITER)
% X: dim x num (columns are sample representations)
num = size(X, 2);
Xt = X'; % num x dim
sq = sum(Xt.^2, 2);
distX = max(sq + sq' - 2 * (Xt * Xt'), 0);
[distX1, idx] = sort(distX, 2, 'ascend');

% Initial local k-NN graph
ii0 = repmat((1:num)', 1, k + 1);
jj0 = idx(:, 2:k+2);
di0 = distX1(:, 2:k+2);
vv0 = (di0(:, k+1) - di0) ./ (k * di0(:, k+1) - sum(di0(:, 1:k), 2) + eps);
A = sparse(ii0(:), jj0(:), vv0(:), num, num);
A = 0.5 * (A + A');
F = laplacian_bottom_eigs(A, c);

if islocal == 1
    nbr = idx(:, 2:k+1); % num x k
    dxiAll = distX1(:, 2:k+1); % num x k
    rowsNbr = repmat((1:num)', 1, k);
    rowsNbrVec = rowsNbr(:);
    colsNbrVec = nbr(:);
end

for iter = 1:NITER
    if islocal == 1
        % Compute ONLY the n*k local pairwise distances ||F_i - F_j||^2
        dfAll = zeros(num, k);
        for t = 1:k
            diffF = F - F(nbr(:, t), :);
            dfAll(:, t) = sum(diffF.^2, 2);
        end
        adAll = -(0.25 * beta * dxiAll + lambda * dfAll) / (2 * r);
        vals = zeros(num, k);
        for i = 1:num
            vals(i, :) = proj_simplex_row(adAll(i, :));
        end
        A = sparse(rowsNbrVec, colsNbrVec, vals(:), num, num);
    else
        sqF = sum(F.^2, 2);
        distf = max(sqF + sqF' - 2 * (F * F'), 0);
        adAll = -(0.25 * beta * distX + lambda * distf) / (2 * r);
        Afull = zeros(num, num);
        for i = 1:num
            Afull(i, :) = proj_simplex_row(adAll(i, :));
        end
        A = sparse(Afull);
    end
    A = 0.5 * (A + A');
    F = laplacian_bottom_eigs(A, c);
end
end

function F = laplacian_bottom_eigs(A, c)
num = size(A, 1);
D = spdiags(sum(A, 2), 0, num, num);
L = D - A;
L = 0.5 * (L + L');
if num <= 450 || c >= floor(num / 3)
    [V, Dmat] = eig(full(L));
    [~, ord] = sort(real(diag(Dmat)), 'ascend');
    F = real(V(:, ord(1:c)));
else
    % Shift-invert sparse eigensolve for smallest c eigenvalues of symmetric PSD L
    Lreg = L + 1e-10 * speye(num);
    try
        optsE = struct('maxit', 300, 'tol', 1e-6);
        [V, Dmat, flag] = eigs(Lreg, c, 'smallestabs', optsE);
        if flag ~= 0 || any(~isfinite(V(:)))
            error('eigs_fallback');
        end
        [~, ord] = sort(real(diag(Dmat)), 'ascend');
        F = real(V(:, ord(1:c)));
    catch
        [V, Dmat] = eig(full(L));
        [~, ord] = sort(real(diag(Dmat)), 'ascend');
        F = real(V(:, ord(1:c)));
    end
end
end

function x = proj_simplex_row(v)
% Exact Euclidean projection onto {x >= 0, sum(x) = 1} (Duchi et al. 2008),
% mathematically identical to EProjSimplex_new(v, 1) without Newton loop overhead.
n = numel(v);
u = sort(v, 'descend');
cssv = cumsum(u) - 1;
ind = 1:n;
cond = u - cssv ./ ind > 0;
rho = find(cond, 1, 'last');
if isempty(rho)
    x = ones(1, n) / n;
else
    theta = cssv(rho) / rho;
    x = max(v - theta, 0);
end
end
