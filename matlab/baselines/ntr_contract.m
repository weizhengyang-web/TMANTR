function [Z,labels,dims]=ntr_contract(X,labels,dims,core,coreLabels,coreDims)
% Exact labeled tensor contraction, implemented through one matrix product.
shared=intersect(labels,coreLabels,'stable');
[~,sharedX]=ismember(shared,labels); [~,sharedG]=ismember(shared,coreLabels);
freeX=find(~ismember(labels,shared)); freeG=find(~ismember(coreLabels,shared));
assert(isequal(dims(sharedX),coreDims(sharedG)));
A=reshape(permute(X,[freeX sharedX]),prod(dims(freeX)),prod(dims(sharedX)));
B=reshape(permute(core,[sharedG freeG]),prod(coreDims(sharedG)),prod(coreDims(freeG)));
labels=[labels(freeX) coreLabels(freeG)]; dims=[dims(freeX) coreDims(freeG)];
shape=dims; if numel(shape)<2, shape=[shape 1]; end
Z=reshape(A*B,shape);
end
