function W = build_pnn_graph(X, p)
%BUILD_PNN_GRAPH  p-近邻图，0-1 权重（GNMF 论文 §3.1 的第 1 种加权方式）
%
%   W = build_pnn_graph(X, p)
%     X  : M×N 数据矩阵（每列一个样本，非负不要求，仅用于度量距离）
%     p  : 近邻数（如论文 §4.2 采用的 p = 5）
%     W  : N×N 对称 0-1 稀疏权重矩阵（无自环）
%
%   构图方式：对每个样本 x_j 找出欧氏距离最近的 p 个样本，建立无向边
%   （与论文 "For each data point x_j, we find its p nearest neighbors and put
%   edges between x_j and its neighbors" 一致；实现时用并集对称化 W = W ∪ W'）。

N  = size(X, 2);
p  = min(p, N - 1);
x2 = sum(X.^2, 1);
D2 = bsxfun(@plus, x2, x2') - 2 * (X' * X);       % 平方欧氏距离
D2 = max(D2, 0); D2(1:N+1:end) = inf;             % 排除自身
[~, idx] = sort(D2, 2, 'ascend');                 % 每行的 p 个最近邻
ii = repmat((1:N)', 1, p);
jj = idx(:, 1:p);
W  = sparse([ii(:); jj(:)], [jj(:); ii(:)], 1, N, N);   % 并集对称化（无向图）
W  = spones(W);
W(1:N+1:end) = 0;                                 % 去掉对角线（无自环）
end
