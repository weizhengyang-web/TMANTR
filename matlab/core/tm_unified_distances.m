function D=tm_unified_distances(X)
s=sum(X.^2,2);D=max(s+s'-2*(X*X'),0);D(1:size(D,1)+1:end)=0;
end
