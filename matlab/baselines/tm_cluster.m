function winner = tm_cluster(X, k)
% V12 evaluation: Lloyd iterations, then select by sum of Euclidean distances.
n = size(X,1);
norm2 = sum(X.*X,2);
best = Inf;
for repeat = 1:200
    means = X(randsample(n,k),:);
    previous = [];
    for step = 1:1000
        costs = sum(means.*means,2)' - 2*(X*means');
        [loss,idx] = min(costs,[],2);
        missing = setdiff(1:k,unique(idx));
        if ~isempty(missing)
            [~,order] = sort(norm2 + loss,'descend');
            idx(order(1:numel(missing))) = missing;
        end
        if isequal(idx,previous), break; end
        membership = sparse(1:n,idx,1,n,k);
        means = full((membership * spdiags(1./sum(membership,1)',0,k,k))' * X);
        previous = idx;
    end
    if step == 1000
        d2 = norm2 + sum(means.*means,2)' - 2*(X*means');
    else
        d2 = norm2 + costs;
    end
    distances = sqrt(max(0,d2(sub2ind([n,k],(1:n)',idx))));
    score = sum(accumarray(idx,distances,[k,1]));
    if score < best
        best = score;
        winner = idx;
    end
end
end
