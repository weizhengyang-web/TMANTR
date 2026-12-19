function [node,logs,H] = ntr_mu(Y,r,W,beta,opts)
% Fixed-objective NTR / GNTR, cyclic block multiplicative updates.
% min .5||Y-TR(node)||_F^2 + beta/2 tr(H'*(D-W)*H).
% H is samples-by-features. No adaptive graph, spectral embedding or rescaling.
if nargin<5, opts=struct; end
if ~isfield(opts,'MaxIter'), opts.MaxIter=100; end
if ~isfield(opts,'InnerIter'), opts.InnerIter=20; end
if ~isfield(opts,'Tol'), opts.Tol=1e-6; end
n=size(Y); d=numel(n); r=r(:)'; assert(numel(r)==d);
assert(all(isfinite(Y(:)))&&all(Y(:)>=0));
assert(beta>=0&&isequal(size(W),[n(end) n(end)]));
assert(norm(W-W','fro')<1e-12&&all(nonzeros(W)>=0));
degree=full(sum(W,2)); node=cell(d,1);
if isfield(opts,'cores'), node=opts.cores(:);
else
    for j=1:d, node{j}=max(rand(r(j),n(j),r(mod(j,d)+1)),eps); end
end
rr=[r r(1)];
for j=1:d, assert(isequal(size(node{j}),[rr(j) n(j) rr(j+1)])); end
normY2=sum(Y(:).^2);
logs.objective=zeros(opts.MaxIter,1); logs.reconstruction=zeros(opts.MaxIter,1);
logs.graph=zeros(opts.MaxIter,1); logs.relativeChange=zeros(opts.MaxIter,1);
logs.blockMaxIncrease=zeros(opts.MaxIter,1);
for it=1:opts.MaxIter
    largestIncrease=0;
    core=node{d};
    [tensor,labels,dims]=ntr_contract(Y,1:d,n,core,[2*d d d+1],...
        [size(core,1) size(core,2) size(core,3)]);
    sampleCache=struct('tensor',tensor,'labels',labels,'dims',dims);
    for j=1:d
        A=reshape(permute(node{j},[2 3 1]),n(j),[]);
        [C,K]=ntr_products(Y,node,j,sampleCache);
        if isfield(opts,'CheckBlocks')&&opts.CheckBlocks
            before=blockObjective(A);
        end
        for inner=1:opts.InnerIter
            if j==d && beta>0
                A=A.*((C+beta*(W*A))./max(A*K+beta*(degree.*A),eps));
            else
                A=A.*(C./max(A*K,eps));
            end
        end
        assert(all(isfinite(A(:)))&&all(A(:)>=0),'Invalid core');
        if isfield(opts,'CheckBlocks')&&opts.CheckBlocks
            after=blockObjective(A);
            largestIncrease=max(largestIncrease,(after-before)/max(1,abs(before)));
        end
        node{j}=permute(reshape(A,[n(j) rr(j+1) rr(j)]),[3 1 2]);
    end
    % Last C,K agree with the final current nonsample core tensors.
    H=A;
    rec=max(0,.5*(normY2-2*sum(sum(H.*C))+sum(sum(H.*(H*K)))));
    graph=.5*beta*sum(sum(H.*(degree.*H-W*H)));
    logs.objective(it)=rec+graph; logs.reconstruction(it)=rec;
    logs.graph(it)=graph; logs.blockMaxIncrease(it)=largestIncrease;
    if it>1
        logs.relativeChange(it)=abs(logs.objective(it)-logs.objective(it-1))/max(1,abs(logs.objective(it-1)));
        assert(logs.objective(it)<=logs.objective(it-1)+1e-8*max(1,abs(logs.objective(it-1))),...
            'Objective increased');
        if logs.relativeChange(it)<opts.Tol, break; end
    end
end
names=fieldnames(logs); for z=1:numel(names), logs.(names{z})=logs.(names{z})(1:it); end
logs.actualIter=it; logs.MaxIter=opts.MaxIter; logs.InnerIter=opts.InnerIter;
    function value=blockObjective(Q)
        value=.5*(normY2-2*sum(sum(Q.*C))+sum(sum(Q.*(Q*K))));
        if j==d && beta>0, value=value+.5*beta*sum(sum(Q.*(degree.*Q-W*Q))); end
    end
end
