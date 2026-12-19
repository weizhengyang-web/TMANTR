function [C,K]=ntr_products(Y,node,j,sampleCache)
% Exact cross-product and Gram through tensor-network contractions.
n=size(Y); d=numel(n); sequence=[j+1:d 1:j-1]; T=[];
for t=sequence
    core=node{t}; left=size(core,1); right=size(core,3);
    M=reshape(permute(core,[1 3 2]),left*right,[]);
    E=reshape(M*M',[left right left right]);
    E=reshape(permute(E,[1 3 2 4]),left^2,right^2);
    if isempty(T), T=E; else, T=T*E; end
end
start=size(node{sequence(1)},1); finish=size(node{sequence(end)},3);
K=reshape(permute(reshape(T,[start start finish finish]),[1 3 2 4]),start*finish,start*finish);
K=(K+K')/2;
if j==d, sequence=1:d-1; else, sequence=[d d-1:-1:j+1 1:j-1]; end
if nargin>=4 && isstruct(sampleCache) && j~=d
    Z=sampleCache.tensor; labels=sampleCache.labels; dims=sampleCache.dims;
    sequence=sequence(sequence~=d);
else
    Z=Y; labels=1:d; dims=n;
end
for t=sequence
    core=node{t}; coreDims=[size(core,1) size(core,2) size(core,3)];
    coreLabels=[d+t t d+mod(t,d)+1];
    [Z,labels,dims]=ntr_contract(Z,labels,dims,core,coreLabels,coreDims);
end
desired=[j d+mod(j,d)+1 d+j]; [~,order]=ismember(desired,labels);
C=reshape(permute(Z,order),n(j),start*finish);
end
