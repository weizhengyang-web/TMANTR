function result = tm_direct_train(X, r, k, c, p, o)
% Direct-discrete TMANTR solver aligned with Section 4 (Eq. 33 & Algorithm 1).
% Supports fast execution, exact self-tests, initialization modes, and ablations A-G.
if nargin == 1 && (ischar(X) || isstring(X)) && strcmpi(string(X), "selftest")
    result = selftest();
    return;
end
if nargin < 6 || isempty(o), o = struct(); end
o = filldefaults(o);
if ~isfield(p, 'rho'), p.rho = 1; end

N = ndims(X);
n = size(X, N);
normX2 = sum(X(:).^2);
% Precompute cyclic permutations of X once to avoid repeated transposes
Xperm = cell(N, 1);
for q = 1:N
    Xperm{q} = permute(X, [q, q+1:N, 1:q-1]);
end
A = makegraph(reshape(X, [], n)', k);
deg = sum(A, 2);
assert(all(deg > 0), 'TMDirect:ZeroDegree', 'Fixed neighborhood graph has zero-degree node.');
invSqrtDeg = 1 ./ sqrt(deg);
P = sparse(A .* (invSqrtDeg * invSqrtDeg'));

% Initialize Z and S
if strcmpi(o.initGraph, 'Z_prop')
    Z = tm_unified_simplex(A);
    if p.rho > 0
        denom0 = 2 * p.rho + p.nu;
        w0 = p.rho / denom0;
        base0 = (p.nu / denom0) * eye(n);
        for j = 1:o.initPropSteps
            Znew = tm_unified_simplex(w0 * (Z + (P * Z')') + base0);
            if max(abs(Znew - Z), [], 'all') < 1e-5
                Z = Znew;
                break;
            end
            Z = Znew;
        end
    else
        Z = eye(n);
    end
    [S, ~, ~, muWarm] = projectgraph(0.5 * (Z + Z'), [], o, []);
else
    [S, ~, ~, muWarm] = projectgraph(A, [], o, []);
    Z = tm_unified_simplex(A);
end

% Initialize positive ring cores and match global intensity scale (exact trace identity)
cores = cell(N, 1);
for q = 1:N
    cores{q} = rand(r(q), size(X, q), r(mod(q, N) + 1));
end
Msum = eye(r(1));
for q = 1:N
    Msum = Msum * reshape(sum(cores{q}, 2), r(q), r(mod(q, N) + 1));
end
scale = (mean(X(:)) / (trace(Msum) / numel(X)))^(1 / N);
for q = 1:N
    cores{q} = cores{q} * scale;
end

% Multistart discrete RatioCut initialization on S^0 (no ground truth)
labels = init_labels(S, c, o);
initialLabels = labels;
initialState = struct('cores', {cores}, 'S', S, 'Z', Z, 'labels', labels);
search = array2table(zeros(0, 6), 'VariableNames', ...
    {'Iteration', 'SingleMoves', 'Swaps', 'JointProposed', 'JointAccepted', 'JointGain'});

[value, parts] = objective(X, normX2, cores, S, Z, labels, P, p, c);
history = histrow(0, value, parts, cores, S, Z, 0, 0, 0, c, labels);
blockDelta = [];
stable = 0;
stop = 'maximum_iterations';
strictMonotone = (~o.inertiaS) && o.cutFeedback;

for it = 1:o.maxIter
    if isfield(o, 'progressFile') && ~isempty(o.progressFile)
        try
            fid = fopen([char(o.progressFile) '.jsonl'], 'a');
            if fid >= 0
                cleaner = onCleanup(@() fclose(fid));
                fprintf(fid, '%s\n', jsonencode(struct('trial', o.progressKey, ...
                    'iteration', it, 'updated', char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss')))));
                clear cleaner;
            end
        catch
            % Monitoring is best effort and must never terminate model training.
        end
    end

    prev = value;
    oldLabels = labels;
    rejected = 0;
    projectionSteps = 0;

    % 1. Update nonnegative ring cores via backtracking projected gradient
    QN = [];
    CN = [];
    for q = 1:N
        [U, Q, C] = tm_tr_gram_cross(X, cores, q, Xperm{q});
        a = p.alpha * (q == N);
        step = 1 / (norm(Q, 2) + 2 * a + p.xi);
        for j = 1:o.coreSteps
            UQ = U * Q;
            if a > 0
                SU = S * U;
                LU = U - SU;
                grad = UQ - C + a * LU + p.xi * U;
                before = 0.5 * sum(UQ .* U, 'all') - sum(C .* U, 'all') + ...
                    0.5 * a * sum(U .* LU, 'all') + 0.5 * p.xi * sum(U.^2, 'all');
            else
                grad = UQ - C + p.xi * U;
                before = 0.5 * sum(UQ .* U, 'all') - sum(C .* U, 'all') + ...
                    0.5 * p.xi * sum(U.^2, 'all');
            end
            eta = step;
            accepted = false;
            for bt = 1:40
                cand = max(U - eta * grad, 0);
                diffU = cand - U;
                diffNormSq = sum(diffU.^2, 'all');
                if diffNormSq == 0
                    accepted = true;
                    break;
                end
                cVal = corecost_fast(cand, Q, C, S, a, p.xi);
                if cVal <= before - 0.1 / (2 * eta) * diffNormSq + 1e-12 * max(1, abs(before))
                    accepted = true;
                    break;
                end
                eta = eta * 0.5;
            end
            assert(accepted, 'TMDirect:CoreBacktrackingFailed', 'Core backtracking failed');
            U = cand;
            if sqrt(diffNormSq) <= 1e-8 * max(1, norm(U, 'fro'))
                break;
            end
        end
        cores{q} = permute(reshape(U, size(X, q), r(mod(q, N) + 1), r(q)), [3, 1, 2]);
        if q == N
            QN = Q;
            CN = C;
        end
        if o.checkBlockDescent, record(); end
    end

    % 2. Update propagation matrix Z
    if ~o.fixedZ && ~o.inertiaS
        denom = 2 * p.rho + p.nu + p.beta;
        if p.rho == 0
            Z = tm_unified_simplex((p.nu * eye(n) + p.beta * S) / denom);
        else
            baseZ = (p.nu * eye(n) + p.beta * S) / denom;
            wZ = p.rho / denom;
            for j = 1:o.zSteps
                Znew = tm_unified_simplex(wZ * (Z + (P * Z')') + baseZ);
                if max(abs(Znew - Z), [], 'all') < 1e-5
                    Z = Znew;
                    break;
                end
                Z = Znew;
            end
        end
    end
    if o.checkBlockDescent, record(); end

    % 3. Update zero-diagonal symmetric doubly stochastic task graph S
    H = reshape(permute(cores{N}, [2, 3, 1]), n, []);
    if p.alpha > 0
        d = (p.alpha / 4) * tm_unified_distances(H);
    else
        d = zeros(n);
    end
    if o.cutFeedback && p.lambda > 0
        counts = accumarray(labels, 1, [c, 1]);
        invCounts = 1 ./ counts(labels);
        d = d + p.lambda * ((invCounts + invCounts') .* (labels ~= labels'));
    end
    if o.inertiaS
        refSym = S; % S is already symmetric
    else
        refSym = 0.5 * (Z + Z');
    end
    V = (2 * p.beta * refSym - d) / (2 * (p.gamma + p.beta));
    [S, projectionSteps, rejected, muWarm] = projectgraph(V, S, o, muWarm);
    if o.checkBlockDescent, record(); end

    % 4. Update discrete RatioCut partition Y
    [labels, singleMoves] = labelsweep(S, labels, c, o.labelScans);
    if o.checkBlockDescent, record(); end

    swaps = 0;
    proposed = 0;
    jointAccepted = 0;
    jointGain = 0;
    if ~strcmpi(o.mode, 'baseline') && singleMoves == 0
        [labels, swaps] = swapsweep(S, labels, c, o.swapBudget);
        if o.checkBlockDescent, record(); end
    end
    if strcmpi(o.mode, 'joint') && singleMoves == 0 && swaps == 0 && mod(it, o.jointEvery) == 0
        [S, labels, proposed, jointAccepted, jointGain] = jointstep(S, labels, H, Z, p, c, o);
        if o.checkBlockDescent, record(); end
    end

    search = [search; array2table([it, singleMoves, swaps, proposed, jointAccepted, jointGain], ...
        'VariableNames', search.Properties.VariableNames)]; %#ok<AGROW>
    [value, parts] = objective(X, normX2, cores, S, Z, labels, P, p, c, QN, CN);
    if strictMonotone
        assert(isfinite(value) && value <= prev + 1e-8 * max(1, abs(prev)), ...
            'TMDirect:ObjectiveIncreased', 'Outer objective increased: %.9g -> %.9g', prev, value);
    end
    changes = sum(labels ~= oldLabels);
    history = [history; histrow(it, value, parts, cores, S, Z, changes, rejected, projectionSteps, c, labels)]; %#ok<AGROW>
    assert(history.Constraint(end) < 1e-8 && all(isfinite(parts)) && ...
        all(cellfun(@(g) all(isfinite(g(:))), cores)));

    rel = abs(value - prev) / max(1, abs(prev));
    if it >= o.minIter && rel < o.tol && changes == 0 && ~rejected
        stable = stable + 1;
    else
        stable = 0;
    end
    if o.verbose && mod(it, 25) == 0
        fprintf('ITER %d J %.9g rel %.2e constraint %.2g labels %d proj %d reject %d\n', ...
            it, value, rel, history.Constraint(end), changes, projectionSteps, rejected);
    end
    if stable >= o.stableRounds
        stop = 'objective_and_labels_stable';
        break;
    end
end

H = reshape(permute(cores{N}, [2, 3, 1]), n, []);
result = struct('cores', {cores}, 'H', H, 'S', S, 'Z', Z, 'A', A, ...
    'labels', labels, 'initialLabels', initialLabels, 'history', history, ...
    'blockDelta', blockDelta, 'stop', stop, 'initialState', initialState, 'search', search);

    function record()
        v = objective(X, normX2, cores, S, Z, labels, P, p, c);
        delta = v - value;
        blockDelta(end + 1) = delta; %#ok<AGROW>
        if strictMonotone
            assert(isfinite(v) && delta <= 1e-9 * max(1, abs(value)), 'Block objective increased');
        end
        value = v;
    end
end

function o = filldefaults(o)
defaults = struct( ...
    'maxIter', 100, ...
    'minIter', 10, ...
    'coreSteps', 20, ...
    'zSteps', 20, ...
    'projectionMax', 2000, ...
    'projectionTol', 1e-9, ...
    'projector', 'newton', ...
    'initStarts', 20, ...
    'initScans', 50, ...
    'labelScans', 10, ...
    'tol', 1e-6, ...
    'stableRounds', 5, ...
    'mode', 'baseline', ...
    'swapBudget', 10, ...
    'jointEvery', 10, ...
    'jointMoves', 6, ...
    'jointSwaps', 6, ...
    'fixedZ', false, ...
    'inertiaS', false, ...
    'cutFeedback', true, ...
    'initGraph', 'A', ...
    'initPropSteps', 30, ...
    'initY', 'random', ...
    'checkBlockDescent', false, ...
    'verbose', false);
names = fieldnames(defaults);
for idx = 1:numel(names)
    fn = names{idx};
    if ~isfield(o, fn)
        o.(fn) = defaults.(fn);
    end
end
end

function labels = init_labels(S, c, o)
n = size(S, 1);
best = Inf;
labels = [];
mode = lower(string(o.initY));
if mode == "seeded" || mode == "mixed"
    % Two-step smoothed affinity for farthest-seed coverage (purely from S^0)
    S2 = S + S * S;
end
for j = 1:o.initStarts
    useSeeded = (mode == "seeded") || (mode == "mixed" && mod(j, 2) == 0);
    if useSeeded
        y = seeded_partition(S2, c);
    else
        ids = randperm(n);
        y = zeros(n, 1);
        y(ids) = mod((0:n-1)', c) + 1;
    end
    [y, ~] = labelsweep(S, y, c, o.initScans);
    val = rcut(S, y, c);
    if val < best
        best = val;
        labels = y;
    end
end
end

function y = seeded_partition(W, c)
% Unsupervised farthest-first graph seeding on W (nonnegative affinity).
n = size(W, 1);
seeds = zeros(c, 1);
seeds(1) = randi(n);
maxAff = W(:, seeds(1));
maxAff(seeds(1)) = Inf;
for r = 2:c
    [~, idx] = min(maxAff);
    seeds(r) = idx;
    maxAff = max(maxAff, W(:, idx));
    maxAff(seeds(1:r)) = Inf;
end
[~, y] = max(W(:, seeds), [], 2);
% Guarantee each seed sits in its own cluster so all c clusters are nonempty
for r = 1:c
    y(seeds(r)) = r;
end
end

function v = corecost_fast(U, Q, C, S, a, xi)
UQ = U * Q;
v = 0.5 * sum(UQ .* U, 'all') - sum(C .* U, 'all') + 0.5 * xi * sum(U.^2, 'all');
if a > 0
    LU = U - S * U;
    v = v + 0.5 * a * sum(U .* LU, 'all');
end
end

function [v, t] = objective(X, normX2, G, S, Z, y, P, p, c, QN, CN)
N = numel(G);
if nargin < 10 || isempty(QN)
    [H, QN, CN] = tm_tr_gram_cross(X, G, N);
else
    H = reshape(permute(G{N}, [2, 3, 1]), size(G{N}, 2), []);
end
recLoss = 0.5 * max(normX2 - 2 * sum(CN .* H, 'all') + sum((H * QN) .* H, 'all'), 0);
SH = S * H;
ZP = (P * Z')';
t = [ ...
    recLoss, ...
    0.5 * p.xi * sum(cellfun(@(g) sum(g.^2, 'all'), G)), ...
    0.5 * p.alpha * sum(H .* (H - SH), 'all'), ...
    p.gamma * sum(S.^2, 'all'), ...
    p.beta * sum((S - Z).^2, 'all'), ...
    p.rho * sum((Z - ZP) .* Z, 'all'), ...
    p.nu * norm(Z - eye(size(Z)), 'fro')^2, ...
    2 * p.lambda * rcut(S, y, c)];
v = sum(t);
end

function T = histrow(it, v, p, G, S, Z, ch, rej, steps, c, y)
res = max([ ...
    max(abs(sum(S, 2) - 1)), ...
    norm(S - S', 'fro'), ...
    max(abs(diag(S))), ...
    max(0, -min(S(:))), ...
    max(abs(sum(Z, 2) - 1)), ...
    max(0, -min(Z(:)))]);
norms = cellfun(@(g) norm(g(:)), G);
count = accumarray(y, 1, [c, 1]);
T = array2table([it, v, p, norms(:)', res, ch, rej, steps, min(count), max(count)], ...
    'VariableNames', [ ...
    {'Iteration', 'Objective', 'Reconstruction', 'Ridge', 'RepresentationGraph', ...
    'GraphNorm', 'GraphPropagation', 'Propagation', 'Anchor', 'DiscreteCut'}, ...
    cellstr(compose('CoreNorm%d', 1:numel(G))), ...
    {'Constraint', 'LabelChanges', 'GraphRejected', 'ProjectionSteps', 'MinCluster', 'MaxCluster'}]);
end

function A = makegraph(X, k)
D = tm_unified_distances(X);
n = size(X, 1);
W = zeros(n);
for i = 1:n
    ids = [1:i-1, i+1:n];
    [d, ord] = sort(D(i, ids));
    ids = ids(ord);
    w = max(d(k+1) - d(1:k), 0);
    if sum(w) < 1e-14
        w = ones(1, k) / k;
    else
        w = w / sum(w);
    end
    W(i, ids(1:k)) = w;
end
A = 0.5 * (W + W');
end

function B = affine(V)
n = size(V, 1);
B = 0.5 * (V + V');
B(1:n+1:end) = 0;
b = 1 - sum(B, 2);
B = B + (b + b') / (n - 2) - sum(b) / ((n - 1) * (n - 2));
B(1:n+1:end) = 0;
end

function S = repair(V)
n = size(V, 1);
B = affine(V);
m = max(0, -min(B(:)));
theta = (n - 1) * m / (1 + (n - 1) * m);
S = (1 - theta) * B + theta * (ones(n) - eye(n)) / (n - 1);
end

function [S, it, rejected, muOut] = projectgraph(V, old, o, muInit)
if nargin < 4, muInit = []; end
muOut = muInit;
if isfield(o, 'projector') && strcmpi(o.projector, 'newton')
    [S, it, ok, muOut] = projectgraph_newton(V, o, muInit);
    if ok
        if isempty(old) || norm(S - V, 'fro')^2 <= norm(old - V, 'fro')^2 + 1e-12 * max(1, norm(old - V, 'fro')^2)
            rejected = 0;
            return;
        end
    end
end
% Fallback / exact Dykstra projector (Eqs. 55-58)
X = 0.5 * (V + V');
E = zeros(size(V));
Q = zeros(size(V));
rejected = 0;
for it = 1:o.projectionMax
    B = affine(X + E);
    E = X + E - B;
    prev = X;
    X = max(B + Q, 0);
    Q = B + Q - X;
    if mod(it, 5) == 0 || it == o.projectionMax
        res = max([norm(X - X', 'fro'), max(abs(sum(X, 2) - 1)), max(abs(diag(X)))]);
        if (res < o.projectionTol && norm(X - prev, 'fro') < o.projectionTol * max(1, norm(X, 'fro'))) || it == o.projectionMax
            candidate = repair(X);
            if isempty(old) || norm(candidate - V, 'fro')^2 <= norm(old - V, 'fro')^2 + 1e-12 * max(1, norm(old - V, 'fro')^2)
                S = candidate;
                return;
            end
        end
    end
end
S = old;
rejected = 1;
end

function [S, it, ok, mu] = projectgraph_newton(V, o, muInit)
% Exact dual semismooth Newton solver for min_{S in C0} 0.5*||S - V||_F^2.
% Uses scale-invariant row-simplex initialization, zero-degree row lift,
% and sparse linear solve when active set density < 12%.
n = size(V, 1);
Vs = 0.5 * (V + V');
Vs(1:n+1:end) = 0;
tol = max(o.projectionTol, 1e-11);
maxSteps = 100;
ok = false;

% Choose warm-start mu if well-conditioned; otherwise scale-invariant row-simplex init
useWarm = (nargin >= 3 && numel(muInit) == n && all(isfinite(muInit)));
if useWarm
    mu = muInit(:);
    S = max(Vs + mu + mu', 0);
    S(1:n+1:end) = 0;
    r = sum(S, 2) - 1;
    if max(abs(r)) > 5 || any(sum(S > 0, 2) == 0)
        useWarm = false;
    end
end
if ~useWarm
    mu = row_simplex_mu_init(Vs);
    S = max(Vs + mu + mu', 0);
    S(1:n+1:end) = 0;
    r = sum(S, 2) - 1;
end
phi = 0.25 * sum(S.^2, 'all') - sum(mu);
posdefOpts = struct('SYM', true, 'POSDEF', true);

for it = 1:maxSteps
    infNorm = max(abs(r));
    if infNorm <= tol
        S = repair(S);
        ok = true;
        return;
    end
    activeMask = (S > 0);
    d = sum(activeMask, 2);
    % Lift any completely inactive rows so active set is nonempty and gradient is well-scaled
    zeroRows = find(d == 0);
    if ~isempty(zeroRows)
        for idx = 1:numel(zeroRows)
            ri = zeroRows(idx);
            rowVals = Vs(ri, :) + mu';
            rowVals(ri) = -Inf;
            mu(ri) = 0.2 - max(rowVals);
        end
        S = max(Vs + mu + mu', 0);
        S(1:n+1:end) = 0;
        r = sum(S, 2) - 1;
        phi = 0.25 * sum(S.^2, 'all') - sum(mu);
        activeMask = (S > 0);
        d = sum(activeMask, 2);
    end
    nnzCount = nnz(activeMask);
    sigma = max(1e-8, min(1e-1, 1e-3 * norm(r)));
    delta = solve_newton_step(activeMask, d, r, sigma, nnzCount, n, posdefOpts);
    slope = r' * delta;
    if ~isfinite(slope) || slope >= -1e-16 * norm(r) * norm(delta)
        sigma2 = max(1e-3, 1e-1 * norm(r));
        delta = solve_newton_step(activeMask, d, r, sigma2, nnzCount, n, posdefOpts);
        slope = r' * delta;
        if ~isfinite(slope) || slope >= 0
            delta = -r ./ (d + 1);
            slope = r' * delta;
        end
    end
    step = 1.0;
    accepted = false;
    for bt = 1:30
        muCand = mu + step * delta;
        Scand = max(Vs + muCand + muCand', 0);
        Scand(1:n+1:end) = 0;
        phiCand = 0.25 * sum(Scand.^2, 'all') - sum(muCand);
        if phiCand <= phi + 1e-4 * step * slope + 1e-13 * max(1, abs(phi))
            mu = muCand;
            S = Scand;
            phi = phiCand;
            r = sum(S, 2) - 1;
            accepted = true;
            break;
        end
        step = step * 0.5;
    end
    if ~accepted
        break;
    end
end
if max(abs(r)) <= 1e-7
    S = repair(S);
    ok = true;
end
end

function mu = row_simplex_mu_init(Vs)
% Scale-invariant dual initializer via exact per-row simplex thresholds on off-diagonal Vs.
n = size(Vs, 1);
W = Vs;
W(1:n+1:end) = -Inf;
U = sort(W, 2, 'descend');
U = U(:, 1:n-1);
cs = cumsum(U, 2) - 1;
k = 1:(n - 1);
rho = sum(U - cs ./ k > 0, 2);
rho = max(rho, 1);
idx = sub2ind([n, n - 1], (1:n)', rho);
theta = cs(idx) ./ rho;
mu = -0.5 * theta;
end

function delta = solve_newton_step(activeMask, d, r, sigma, nnzCount, n, posdefOpts)
if n >= 300 && nnzCount < 0.12 * n * n
    Hsp = sparse(double(activeMask)) + spdiags(d + sigma, 0, n, n);
    delta = -Hsp \ r;
else
    H = double(activeMask);
    H(1:n+1:end) = d + sigma;
    try
        delta = linsolve(H, -r, posdefOpts);
    catch
        H(1:n+1:end) = d + max(sigma, 1e-3);
        delta = -H \ r;
    end
end
end

function v = rcut(S, y, c)
counts = accumarray(y, 1, [c, 1]);
assert(all(counts > 0));
a = zeros(c, 1);
for r = 1:c
    a(r) = sum(S(y == r, y == r), 'all');
end
v = c - sum(a ./ counts);
end

function [y, moves] = labelsweep(S, y, c, scans)
n = numel(y);
counts = accumarray(y, 1, [c, 1]);
B = zeros(n, c);
for r = 1:c
    B(:, r) = sum(S(:, y == r), 2);
end
a = zeros(c, 1);
for r = 1:c
    a(r) = sum(B(y == r, r));
end
moves = 0;
for pass = 1:scans
    changed = 0;
    for i = 1:n
        src = y(i);
        if counts(src) == 1, continue; end
        delta = -(a(src) - 2 * B(i, src)) / (counts(src) - 1) ...
            - (a + 2 * B(i, :)') ./ (counts + 1) ...
            + a(src) / counts(src) + a ./ counts;
        delta(src) = Inf;
        [best, dst] = min(delta);
        if best < -1e-12
            a(src) = a(src) - 2 * B(i, src);
            a(dst) = a(dst) + 2 * B(i, dst);
            counts(src) = counts(src) - 1;
            counts(dst) = counts(dst) + 1;
            B(:, src) = B(:, src) - S(:, i);
            B(:, dst) = B(:, dst) + S(:, i);
            y(i) = dst;
            changed = changed + 1;
        end
    end
    moves = moves + changed;
    if changed == 0, break; end
end
end

function checks = selftest()
rng(99);
n = 9;
V = randn(n);
B = affine(V);
S = repair(V);
assert(max(abs(sum(S, 2) - 1)) < 1e-12 && min(S(:)) > -1e-12 && norm(S - S', 'fro') < 1e-12 && all(diag(S) == 0));
E = (ones(n) - eye(n)) / (n - 1);
T = affine(randn(n)) - E;
assert(abs(sum((V - B) .* T, 'all')) < 1e-10);
oDyk = struct('projectionMax', 5000, 'projectionTol', 1e-11, 'projector', 'dykstra');
oNew = struct('projectionMax', 5000, 'projectionTol', 1e-11, 'projector', 'newton');
[S, ~, rej] = projectgraph(V, [], oDyk);
assert(~rej);
[Sn, ~, rejn] = projectgraph(V, [], oNew);
assert(~rejn && norm(S - Sn, 'fro') < 1e-9, 'Newton vs Dykstra projection mismatch');
% Stress-test Newton on extreme negative scale (-1e4 * dist) and block-constant matrix
Vext = -1e4 * tm_unified_distances(rand(12, 5));
[Sext, itExt, okExt] = projectgraph_newton(Vext, oNew, []);
assert(okExt && itExt < 40 && max(abs(sum(Sext, 2) - 1)) < 1e-10 && all(diag(Sext) == 0));
lblBlk = repelem((1:3)', 4);
Vblk = -0.5 * double(lblBlk ~= lblBlk');
[Sblk, itBlk, okBlk] = projectgraph_newton(Vblk, oNew, []);
assert(okBlk && itBlk < 20 && max(abs(sum(Sblk, 2) - 1)) < 1e-10 && all(diag(Sblk) == 0));
for j = 1:20
    T = repair(randn(n));
    assert(sum((V - S) .* (T - S), 'all') < 1e-7);
end
y = mod((0:n-1)', 3) + 1;
before = rcut(S, y, 3);
[y2, ~] = labelsweep(S, y, 3, 50);
assert(rcut(S, y2, 3) <= before + 1e-12);
na = sum(y == 1);
nb = sum(y == 2);
i = 1;
a = sum(S(y == 1, y == 1), 'all');
b = sum(S(y == 2, y == 2), 'all');
delta = -(a - 2 * sum(S(i, y == 1))) / (na - 1) - (b + 2 * sum(S(i, y == 2))) / (nb + 1) + a / na + b / nb;
yp = y;
yp(i) = 2;
assert(abs(rcut(S, yp, 3) - before - delta) < 1e-12);
G = {rand(2, 3, 2), rand(2, 4, 2), rand(2, 5, 2)};
X = rand(3, 4, 5);
errs = zeros(1, 3);
for q = 1:3
    [U, C, Z] = tm_unified_unfold(X, G, q);
    errs(q) = norm(Z - U * C, 'fro')^2;
    [U2, K2, C2] = tm_tr_gram_cross(X, G, q);
    assert(norm(U2 - U, 'fro') < 1e-12);
    assert(norm(K2 - C * C', 'fro') / max(1, norm(C * C', 'fro')) < 1e-11);
    assert(norm(C2 - Z * C', 'fro') / max(1, norm(Z * C', 'fro')) < 1e-11);
end
assert(max(errs) - min(errs) < 1e-10);
% Also verify 4-mode asymmetric-rank tensor-ring contraction (both left and right directions)
G4 = {rand(2, 6, 3), rand(3, 5, 4), rand(4, 3, 7), rand(7, 9, 2)};
X4 = rand(6, 5, 3, 9);
for q = 1:4
    [U, B, Xq] = tm_unified_unfold(X4, G4, q);
    [U2, K2, C2] = tm_tr_gram_cross(X4, G4, q);
    assert(norm(U2 - U, 'fro') < 1e-12);
    assert(norm(K2 - B * B', 'fro') / max(1, norm(B * B', 'fro')) < 1e-11);
    assert(norm(C2 - Xq * B', 'fro') / max(1, norm(Xq * B', 'fro')) < 1e-11);
end
U = rand(9, 4);
Q = rand(4, 7);
C = rand(9, 7) * Q';
Q = Q * Q';
d = randn(size(U));
epsi = 1e-6;
grad = U * Q - C + 0.3 * (U - S * U) + 0.01 * U;
num = (corecost_fast(U + epsi * d, Q, C, S, 0.3, 0.01) - corecost_fast(U - epsi * d, Q, C, S, 0.3, 0.01)) / (2 * epsi);
assert(abs(num - sum(grad .* d, 'all')) < 1e-6);

% Test all ablation variants A-G and Z_prop/seeded init on a small tensor
rng(7);
Xt = rand(4, 5, 18);
pBase = struct('alpha', 0.03, 'gamma', 0.1, 'beta', 2, 'nu', 1, 'lambda', 0.05, 'xi', 0.01, 'rho', 1);
oBase = filldefaults(struct('maxIter', 5, 'coreSteps', 5, 'zSteps', 5, 'initStarts', 4, 'initScans', 10, ...
    'checkBlockDescent', true, 'mode', 'baseline'));
variants = {'A', 'B', 'C', 'D', 'E', 'F', 'G', 'Z_prop_seeded'};
for vi = 1:numel(variants)
    pv = pBase;
    ov = oBase;
    switch variants{vi}
        case 'B', pv.rho = 0;
        case 'C', pv.beta = 0;
        case 'D', pv.alpha = 0;
        case 'E', pv.alpha = 0; pv.beta = 0;
        case 'F', ov.inertiaS = true;
        case 'G', ov.cutFeedback = false;
        case 'Z_prop_seeded', ov.initGraph = 'Z_prop'; ov.initY = 'seeded';
    end
    res = tm_direct_train(Xt, [2, 2, 2], 4, 3, pv, ov);
    assert(max(res.history.Constraint) < 1e-8);
    assert(numel(unique(res.labels)) == 3);
    if ~ov.inertiaS && ov.cutFeedback
        assert(all(diff(res.history.Objective) <= 1e-8 * max(1, abs(res.history.Objective(1)))));
    end
end

searchtest();
checks = struct('passed', true, 'affineProjection', true, 'feasibleRepair', true, ...
    'projectionVariational', true, 'labelDelta', true, 'tensorUnfolding', true, ...
    'coreGradient', true, 'ablationsAG', true, 'swapDelta', true, 'jointAcceptance', true);
fprintf('SELFTEST PASSED (including ablations A-G and Z_prop/seeded init)\n');
end

function candidates = swapcandidates(S, y, c)
n = numel(y);
counts = accumarray(y, 1, [c, 1]);
B = zeros(n, c);
for r = 1:c
    B(:, r) = sum(S(:, y == r), 2);
end
candidates = zeros(n * (n - 1) / 2, 3);
pos = 0;
for i = 1:n-1
    js = find(y(i+1:n) ~= y(i)) + i;
    js = js(:);
    a = y(i);
    b = y(js);
    gainA = -2 * B(i, a) + 2 * B(js, a) - 2 * S(i, js)';
    gainB = -2 * B(sub2ind([n, c], js, b)) + 2 * B(i, b)' - 2 * S(i, js)';
    delta = -gainA / counts(a) - gainB ./ counts(b);
    m = numel(js);
    candidates(pos + (1:m), :) = [delta, repmat(i, m, 1), js];
    pos = pos + m;
end
candidates = sortrows(candidates(1:pos, :), [1, 2, 3]);
end

function [y, accepted] = swapsweep(S, y, c, budget)
accepted = 0;
for step = 1:budget
    candidates = swapcandidates(S, y, c);
    if isempty(candidates) || candidates(1, 1) >= -1e-12, break; end
    i = candidates(1, 2);
    j = candidates(1, 3);
    yp = y;
    yp([i, j]) = y([j, i]);
    before = rcut(S, y, c);
    after = rcut(S, yp, c);
    assert(abs(after - before - candidates(1, 1)) < 1e-9, 'Swap delta mismatch');
    if after >= before - 1e-12, break; end
    y = yp;
    accepted = accepted + 1;
end
end

function candidates = movecandidates(S, y, c)
n = numel(y);
counts = accumarray(y, 1, [c, 1]);
B = zeros(n, c);
a = zeros(c, 1);
for r = 1:c
    B(:, r) = sum(S(:, y == r), 2);
    a(r) = sum(B(y == r, r));
end
candidates = zeros(n * c, 3);
pos = 0;
for i = 1:n
    src = y(i);
    if counts(src) == 1, continue; end
    delta = -(a(src) - 2 * B(i, src)) / (counts(src) - 1) ...
        - (a + 2 * B(i, :)') ./ (counts + 1) ...
        + a(src) / counts(src) + a ./ counts;
    dst = setdiff((1:c)', src);
    m = numel(dst);
    candidates(pos + (1:m), :) = [delta(dst), repmat(i, m, 1), dst];
    pos = pos + m;
end
candidates = sortrows(candidates(1:pos, :), [1, 2, 3]);
end

function [S, y, proposed, accepted, gain] = jointstep(S, y, H, Z, p, c, o)
mc = movecandidates(S, y, c);
sc = swapcandidates(S, y, c);
mc = mc(1:min(o.jointMoves, size(mc, 1)), :);
sc = sc(1:min(o.jointSwaps, size(sc, 1)), :);
base = qcost(S, y, H, Z, p, c);
best = base;
bestS = S;
bestY = y;
proposed = size(mc, 1) + size(sc, 1);
hd = (p.alpha / 4) * tm_unified_distances(H);
for t = 1:proposed
    yp = y;
    if t <= size(mc, 1)
        yp(mc(t, 2)) = mc(t, 3);
    else
        j = t - size(mc, 1);
        ids = sc(j, 2:3);
        yp(ids) = y(fliplr(ids));
    end
    counts = accumarray(yp, 1, [c, 1]);
    assert(all(counts > 0));
    d = hd + p.lambda * ((1 ./ counts(yp) + 1 ./ counts(yp)') .* (yp ~= yp'));
    V = (p.beta * (Z + Z') - d) / (2 * (p.gamma + p.beta));
    [Sp, ~, ~] = projectgraph(V, S, o);
    v = qcost(Sp, yp, H, Z, p, c);
    if v < best - 1e-10 * max(1, abs(best))
        best = v;
        bestS = Sp;
        bestY = yp;
    end
end
accepted = best < base - 1e-10 * max(1, abs(base));
gain = base - best;
if accepted
    S = bestS;
    y = bestY;
end
end

function v = qcost(S, y, H, Z, p, c)
v = 0.5 * p.alpha * sum(H .* (H - S * H), 'all') + p.gamma * norm(S, 'fro')^2 + ...
    p.beta * norm(S - Z, 'fro')^2 + 2 * p.lambda * rcut(S, y, c);
end

function searchtest()
rng(123);
n = 9;
c = 3;
S = repair(randn(n));
y = mod((0:n-1)', c) + 1;
sc = swapcandidates(S, y, c);
before = rcut(S, y, c);
for t = 1:size(sc, 1)
    yp = y;
    ids = sc(t, 2:3);
    yp(ids) = y(fliplr(ids));
    assert(abs(rcut(S, yp, c) - before - sc(t, 1)) < 1e-10);
end
mc = movecandidates(S, y, c);
for t = 1:size(mc, 1)
    yp = y;
    yp(mc(t, 2)) = mc(t, 3);
    assert(abs(rcut(S, yp, c) - before - mc(t, 1)) < 1e-10);
end
[yp, ~] = swapsweep(S, y, c, 10);
assert(rcut(S, yp, c) <= before + 1e-10);
H = rand(n, 4);
Z = tm_unified_simplex(rand(n));
p = struct('alpha', 0.03, 'gamma', 0.1, 'beta', 2, 'lambda', 0.01);
o = struct('jointMoves', 6, 'jointSwaps', 6, 'projectionMax', 2000, 'projectionTol', 1e-10);
[Sp, yp, ~, ~, ~] = jointstep(S, y, H, Z, p, c, o);
assert(qcost(Sp, yp, H, Z, p, c) <= qcost(S, y, H, Z, p, c) + 1e-10);
assert(max(abs(sum(Sp, 2) - 1)) < 1e-8 && min(Sp(:)) > -1e-12 && max(abs(diag(Sp))) < 1e-12);
end
