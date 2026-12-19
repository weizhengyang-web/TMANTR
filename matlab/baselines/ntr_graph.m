function [W,info] = ntr_graph(Y,p)
% Paper Eq.(14): binary MUTUAL nearest neighbors, exclude self explicitly.
n=size(Y,ndims(Y)); X=reshape(Y,[],n)';
sq=sum(X.^2,2); distances=max(0,sq+sq'-2*(X*X'));
distances(1:n+1:end)=Inf; [~,order]=sort(distances,2,'ascend');
rows=repmat((1:n)',1,p); cols=order(:,1:p);
directed=sparse(rows(:),cols(:),1,n,n);
W=spones(directed.*directed');
assert(nnz(diag(W))==0&&norm(W-W','fro')==0);
info=struct('p',p,'rule','binary mutual kNN, squared Euclidean on original pixels',...
    'edges',nnz(W)/2,'isolated',sum(sum(W,2)==0),'meanDegree',full(mean(sum(W,2))));
end
