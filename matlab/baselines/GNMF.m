function [U, V, info] = GNMF(X, K, p, lambda, opts)
%GNMF  Graph Regularized Nonnegative Matrix Factorization（Cai et al., TPAMI 2011）
%
%   完全按论文 "Graph Regularized Nonnegative Matrix Factorization for Data
%   Representation" 的 F-norm 形式（§3.1 式(6) ~ §3.2 式(14)(15)(16)）实现：
%
%     min_{U,V>=0}  O1 = ||X - U V'||_F^2 + lambda * Tr(V' L V)
%
%   其中 L = D - W 为 p-近邻图（0-1 权重）的图拉普拉斯，D = diag(sum(W,2))。
%   乘法更新规则（论文式 (14)(15)）：
%     U <- U .* (X V)               ./ (U V'V)
%     V <- V .* (X'U + lambda W V)  ./ (V U'U + lambda D V)
%   收敛后按论文式 (16) 把 U 的每个列向量归一化到单位欧氏长度，V 相应缩放，
%   使 U V' 不变。
%
%   [U, V, info] = GNMF(X, K, p, lambda, opts)
%
%   输入
%     X       M×N 非负数据矩阵，每列一个样本（论文记号 X ∈ R^{M×N}）
%     K       因子数（低维表示维数；聚类时取真实类别数 c）
%     p       p-近邻图的近邻数
%     lambda  图正则参数 λ >= 0（λ = 0 时退化为标准 NMF）
%     opts    （可选）结构体
%               .W          外部给定的权重矩阵（跳过构图，用于复现/消融）
%               .MaxIter    最大迭代次数（默认 200；论文 Fig.5 显示通常 100 次内收敛）
%               .tol        相对目标函数变化收敛阈值（默认 1e-5）
%               .U0, .V0    初始因子矩阵（默认 rand）
%               .seed       随机种子（设置后所有随机数由此驱动）
%               .verbose    逐迭代打印
%               .normalizeU 结束时是否按式 (16) 归一化（默认 true）
%
%   输出
%     U       M×K 基矩阵（列已单位化）
%     V       N×K 系数矩阵；V 的第 j 行 z_j' 即样本 x_j 在新基下的表示
%     info    .obj 每次迭代的目标函数值（用于收敛曲线）
%             .W .D .L .K .p .lambda .nIter .converged
%
%   示例
%     [U, V] = GNMF(X, 20, 5, 100);            % 论文 §4.2 默认设置（p=5, λ=100）
%     label  = tm_cluster(V, 20);

if nargin < 5, opts = struct(); end
if ~isfield(opts,'MaxIter'),    opts.MaxIter    = 200;   end
if ~isfield(opts,'tol'),        opts.tol        = 1e-5;  end
if ~isfield(opts,'verbose'),    opts.verbose    = false; end
if ~isfield(opts,'normalizeU'), opts.normalizeU = true;  end
if isfield(opts,'seed') && ~isempty(opts.seed), rng(opts.seed); end

[M, N] = size(X);
if any(X(:) < 0)
    error('GNMF: X 必须非负（NMF/GNMF 的基本前提）。');
end

% ---------------- ① p-近邻图（0-1 权重，论文 §3.1） ----------------
if isfield(opts,'W') && ~isempty(opts.W)
    W = sparse(opts.W);
else
    W = build_pnn_graph(X, p);
end
d = full(sum(W, 2));  d(d < eps) = eps;
D = spdiags(d, 0, N, N);
L = D - W;                                        % 图拉普拉斯 L = D - W

% ---------------- ② 随机初始化 ----------------
if isfield(opts,'U0') && ~isempty(opts.U0), U = opts.U0; else, U = rand(M, K); end
if isfield(opts,'V0') && ~isempty(opts.V0), V = opts.V0; else, V = rand(N, K); end
U = max(U, eps); V = max(V, eps);

% ---------------- ③ 乘法迭代（论文式 (14)(15)） ----------------
xNorm2 = sum(X(:).^2);
obj    = zeros(opts.MaxIter, 1);
XV     = X * V;                                   % 复用：U 的分子 / 目标函数
for it = 1:opts.MaxIter
    % U 的更新与原始 NMF 完全相同（论文式 (14)）
    U = U .* (XV ./ max(U * (V' * V), eps));
    % V 的更新引入图正则项（论文式 (15)：分子 +λWV，分母 +λDV）
    XU = X' * U;
    V  = V .* ((XU + lambda * (W * V)) ./ ...
               max(V * (U' * U) + lambda * (D * V), eps));
    XV = X * V;                                   % 供下一次 U 更新与目标函数使用

    % O1 = ||X - UV'||_F^2 + λ Tr(V'LV)（用迹恒等式等价的快速形式）
    obj(it) = xNorm2 - 2 * sum(sum(XV .* U)) ...
              + sum(sum((U' * U) .* (V' * V))) + lambda * sum(sum(V .* (L * V)));
    if opts.verbose
        fprintf('  [GNMF] iter %3d  obj=%.6e\n', it, obj(it));
    end
    if it > 10 && abs(obj(it) - obj(it-1)) / max(abs(obj(it-1)), eps) < opts.tol
        obj = obj(1:it); break;
    end
end

% ---------------- ④ U 列单位化（论文式 (16)），UV' 不变 ----------------
if opts.normalizeU
    nrm = sqrt(sum(U.^2, 1)); nrm(nrm < eps) = eps;
    U   = U ./ nrm;                 % 列单位长度
    V   = V .* nrm;                 % 相应缩放 V，保持 U V' 不变
end

info = struct('obj', obj, 'W', W, 'D', D, 'L', L, 'K', K, 'p', p, ...
              'lambda', lambda, 'nIter', numel(obj), ...
              'converged', numel(obj) < opts.MaxIter);
end
