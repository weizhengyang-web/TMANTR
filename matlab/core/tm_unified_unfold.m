function [U,B,Yn]=tm_unified_unfold(Y,cores,q)
% Same cyclic ordering for the data and the contracted complementary chain.
d=numel(cores);order=[q:d,1:q-1];A=cores{q};
U=reshape(permute(A,[2,3,1]),size(A,2),[]);
ids=[q+1:d,1:q-1];P=cores{ids(1)};
for j=2:numel(ids)
    G=cores{ids(j)};a=size(P,1);b=size(P,2);z=size(G,3);
    P=reshape(reshape(P,a*b,size(P,3))*reshape(G,size(G,1),[]),a,b*size(G,2),z);
end
B=reshape(permute(P,[1,3,2]),size(U,2),[]);
Yn=reshape(permute(Y,order),size(Y,q),[]);
end
