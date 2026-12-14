function score=tm_adjusted_rand(truth,prediction)
% Hubert-Arabie adjusted Rand index, invariant to label permutations.
% https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html
truth=truth(:); prediction=prediction(:); n=numel(truth);
assert(n==numel(prediction)&&all(isfinite(truth))&&all(isfinite(prediction)));
if n<2, score=1; return; end
[~,~,a]=unique(truth); [~,~,b]=unique(prediction);
C=accumarray([a b],1); pairs=@(x) x.*(x-1)/2;
both=sum(pairs(C),'all'); left=sum(pairs(sum(C,2))); right=sum(pairs(sum(C,1)));
expected=left*right/pairs(n); upper=(left+right)/2;
if upper==expected, score=1; else, score=(both-expected)/(upper-expected); end
assert(isfinite(score)&&score>=-1-1e-12&&score<=1+1e-12);
end
