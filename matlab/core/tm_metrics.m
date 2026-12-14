function values = tm_metrics(truth, labels)
% ACC, geometric-mean NMI, and Hubert-Arabie ARI as percentages.
truth = truth(:);
labels = labels(:);
assert(~isempty(truth) && numel(truth) == numel(labels));
assert(all(isfinite(truth)) && all(isfinite(labels)));
[~, ~, a] = unique(truth);
[~, ~, b] = unique(labels);
counts = accumarray([a, b], 1);
matches = matchpairs(-counts, 0);
accuracy = sum(counts(sub2ind(size(counts), matches(:,1), matches(:,2)))) / numel(a);

joint = counts / numel(a);
left = sum(joint, 2);
right = sum(joint, 1);
independent = left * right;
active = joint > 0;
mutual = sum(joint(active) .* log(joint(active) ./ independent(active)));
normalizer = sqrt(sum(left .* log(left)) * sum(right .* log(right)));
if normalizer > 0
    nmi = mutual / normalizer;
else
    nmi = double(numel(left) == numel(right));
end
values = 100 * [accuracy, nmi, tm_adjusted_rand(truth, labels)];
end

