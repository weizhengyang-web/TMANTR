function X=tm_unified_simplex(V)
% Duchi sorting projection, translated per row for numerical stability.
assert(isreal(V)&&all(isfinite(V(:))),'TMUnified:Projection','Nonfinite projection input');
V=V-max(V,[],2);[n,m]=size(V); U=sort(V,2,'descend'); cs=cumsum(U,2)-1;
rho=sum(U-cs./(1:m)>0,2);idx=sub2ind([n,m],(1:n)',rho);
X=max(V-cs(idx)./rho,0);
end
