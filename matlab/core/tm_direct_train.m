function result=tm_direct_train(X,r,k,c,p,o)
N=ndims(X);n=size(X,N);A=makegraph(reshape(X,[],n)',k);deg=sum(A,2);assert(all(deg>0));P=sparse(A./sqrt(deg*deg'));La=speye(n)-P;
[S,~,~]=projectgraph(A,[],o);Z=tm_unified_simplex(A);
cores=cell(N,1);for q=1:N,cores{q}=rand(r(q),size(X,q),r(mod(q,N)+1));end
[U,B,~]=tm_unified_unfold(X,cores,N);scale=(mean(X(:))/mean(U*B,'all'))^(1/N);for q=1:N,cores{q}=cores{q}*scale;end
best=Inf;
for j=1:o.initStarts
 ids=randperm(n);y=zeros(n,1);y(ids)=mod((0:n-1)',c)+1;
 [y,~]=labelsweep(S,y,c,o.initScans);val=rcut(S,y,c);
 if val<best,best=val;labels=y;end
end
initialState=struct('cores',{cores},'S',S,'Z',Z,'labels',labels);
search=array2table(zeros(0,6),'VariableNames',{'Iteration','SingleMoves','Swaps','JointProposed','JointAccepted','JointGain'});
initialLabels=labels;[value,parts]=objective(X,cores,S,Z,labels,La,p,c);
history=histrow(0,value,parts,cores,S,Z,0,0,0,c,labels);blockDelta=[];stable=0;stop='maximum_iterations';
for it=1:o.maxIter
 if isfield(o,'progressFile')
  try
   fid=fopen([o.progressFile '.jsonl'],'a');
   if fid>=0
    cleaner=onCleanup(@()fclose(fid));
    fprintf(fid,'%s\n',jsonencode(struct('trial',o.progressKey,'iteration',it,'updated',char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')))));
    clear cleaner;
   end
  catch
   % Monitoring is best effort and must never terminate model training.
  end
 end
 prev=value;oldLabels=labels;rejected=0;projectionSteps=0;
 for q=1:N
  [U,B,Xq]=tm_unified_unfold(X,cores,q);Q=B*B';C=Xq*B';a=p.alpha*(q==N);
  if q==N,L=eye(n)-S;else,L=zeros(size(U,1));end
  step=1/(norm(Q,2)+2*a+p.xi);
  for j=1:o.coreSteps
   grad=U*Q-C+a*L*U+p.xi*U;before=corecost(U,Q,C,L,a,p.xi);eta=step;accepted=false;
   for bt=1:40
    cand=max(U-eta*grad,0);diff=cand-U;
    if corecost(cand,Q,C,L,a,p.xi)<=before-.1/(2*eta)*sum(diff.^2,'all')+1e-12*max(1,abs(before)),accepted=true;break;end
    eta=eta/2;
   end
   assert(accepted,'Core backtracking failed');U=cand;
  end
  cores{q}=permute(reshape(U,size(X,q),r(mod(q,N)+1),r(q)),[3,1,2]);record();
 end
 if ~o.fixedZ
 for j=1:o.zSteps,Z=tm_unified_simplex((p.rho*Z+p.rho*Z*P+p.nu*eye(n)+p.beta*S)/(2*p.rho+p.nu+p.beta));end
 end
 record();H=reshape(permute(cores{N},[2,3,1]),n,[]);counts=accumarray(labels,1,[c,1]);
 d=p.alpha/4*tm_unified_distances(H)+p.lambda*((1./counts(labels)+1./counts(labels)') .*(labels~=labels'));
 V=(2*p.beta*(Z+Z')/2-d)/(2*(p.gamma+p.beta));
 [S,projectionSteps,rejected]=projectgraph(V,S,o);record();
 [labels,singleMoves]=labelsweep(S,labels,c,o.labelScans);record();
 swaps=0;proposed=0;jointAccepted=0;jointGain=0;
 if ~strcmp(o.mode,'baseline') && singleMoves==0
  [labels,swaps]=swapsweep(S,labels,c,o.swapBudget);record();
 end
 if strcmp(o.mode,'joint') && singleMoves==0 && swaps==0 && mod(it,o.jointEvery)==0
  [S,labels,proposed,jointAccepted,jointGain]=jointstep(S,labels,H,Z,p,c,o);record();
 end
 search=[search;array2table([it,singleMoves,swaps,proposed,jointAccepted,jointGain],'VariableNames',search.Properties.VariableNames)];
 [value,parts]=objective(X,cores,S,Z,labels,La,p,c);changes=sum(labels~=oldLabels);
 history=[history;histrow(it,value,parts,cores,S,Z,changes,rejected,projectionSteps,c,labels)];
 assert(history.Constraint(end)<1e-8&&all(isfinite(parts))&&all(cellfun(@(g)all(isfinite(g(:))),cores)));
 rel=abs(value-prev)/max(1,abs(prev));
 if it>=20&&rel<o.tol&&changes==0&&~rejected,stable=stable+1;else,stable=0;end
 if mod(it,25)==0,fprintf('ITER %d J %.9g constraint %.2g labels %d proj %d reject %d\n',it,value,history.Constraint(end),changes,projectionSteps,rejected);end
 if stable>=o.stableRounds,stop='objective_and_labels_stable';break;end
end
result=struct('cores',{cores},'S',S,'Z',Z,'A',A,'labels',labels,'initialLabels',initialLabels,'history',history,'blockDelta',blockDelta,'stop',stop,'initialState',initialState,'search',search);
 function record()
  v=objective(X,cores,S,Z,labels,La,p,c);delta=v-value;blockDelta(end+1)=delta;
  assert(isfinite(v)&&delta<=1e-9*max(1,abs(value)),'Block objective increased');value=v;
 end
end
function v=corecost(U,Q,C,L,a,xi)
v=.5*sum((U*Q).*U,'all')-sum(C.*U,'all')+.5*a*sum(U.*(L*U),'all')+.5*xi*sum(U.^2,'all');
end
function [v,t]=objective(X,G,S,Z,y,La,p,c)
[H,B,Xn]=tm_unified_unfold(X,G,numel(G));L=eye(size(S))-S;
t=[.5*norm(Xn-H*B,'fro')^2,.5*p.xi*sum(cellfun(@(g)sum(g.^2,'all'),G)),...
 .5*p.alpha*sum(H.*(L*H),'all'),p.gamma*sum(S.^2,'all'),p.beta*sum((S-Z).^2,'all'),...
 p.rho*sum((Z*La).*Z,'all'),p.nu*norm(Z-eye(size(Z)),'fro')^2,2*p.lambda*rcut(S,y,c)];v=sum(t);
end
function T=histrow(it,v,p,G,S,Z,ch,rej,steps,c,y)
res=max([max(abs(sum(S,2)-1)),norm(S-S','fro'),max(abs(diag(S))),max(0,-min(S(:))),max(abs(sum(Z,2)-1)),max(0,-min(Z(:)))]);
norms=cellfun(@(g)norm(g(:)),G);count=accumarray(y,1,[c,1]);
T=array2table([it,v,p,norms(:)',res,ch,rej,steps,min(count),max(count)],'VariableNames',[...
 {'Iteration','Objective','Reconstruction','Ridge','RepresentationGraph','GraphNorm','GraphPropagation','Propagation','Anchor','DiscreteCut'},cellstr(compose('CoreNorm%d',1:numel(G))),{'Constraint','LabelChanges','GraphRejected','ProjectionSteps','MinCluster','MaxCluster'}]);
end
function A=makegraph(X,k)
D=tm_unified_distances(X);n=size(X,1);W=zeros(n);
for i=1:n
 ids=[1:i-1,i+1:n];[d,ord]=sort(D(i,ids));ids=ids(ord);w=max(d(k+1)-d(1:k),0);
 if sum(w)<1e-14,w=ones(1,k)/k;else,w=w/sum(w);end
 W(i,ids(1:k))=w;
end
A=(W+W')/2;
end
function B=affine(V)
n=size(V,1);B=(V+V')/2;B(1:n+1:end)=0;b=1-sum(B,2);
B=B+(b+b')/(n-2)-sum(b)/((n-1)*(n-2));B(1:n+1:end)=0;
end
function S=repair(V)
n=size(V,1);B=affine(V);m=max(0,-min(B(:)));theta=(n-1)*m/(1+(n-1)*m);
S=(1-theta)*B+theta*(ones(n)-eye(n))/(n-1);
end
function [S,it,rejected]=projectgraph(V,old,o)
X=V;E=zeros(size(V));Q=E;rejected=0;candidate=[];
for it=1:o.projectionMax
 B=affine(X+E);E=X+E-B;prev=X;X=max(B+Q,0);Q=B+Q-X;
 if mod(it,10)==0||it==o.projectionMax
  res=max([norm(X-X','fro'),max(abs(sum(X,2)-1)),max(abs(diag(X)))]);
  if (res<o.projectionTol&&norm(X-prev,'fro')<o.projectionTol*max(1,norm(X,'fro')))||it==o.projectionMax
   candidate=repair(X);
   if isempty(old)||norm(candidate-V,'fro')^2<=norm(old-V,'fro')^2+1e-12*max(1,norm(old-V,'fro')^2)
    S=candidate;return;
   end
  end
 end
end
S=old;rejected=1;
end
function v=rcut(S,y,c)
counts=accumarray(y,1,[c,1]);assert(all(counts>0));a=zeros(c,1);
for r=1:c,a(r)=sum(S(y==r,y==r),'all');end
v=c-sum(a./counts);
end
function [y,moves]=labelsweep(S,y,c,scans)
n=numel(y);counts=accumarray(y,1,[c,1]);B=zeros(n,c);
for r=1:c,B(:,r)=sum(S(:,y==r),2);end
a=zeros(c,1);for r=1:c,a(r)=sum(B(y==r,r));end
moves=0;
for pass=1:scans
 changed=0;
 for i=1:n
  src=y(i);if counts(src)==1,continue;end
  delta=-(a(src)-2*B(i,src))/(counts(src)-1)-(a+2*B(i,:)')./(counts+1)+a(src)/counts(src)+a./counts;
  delta(src)=Inf;[best,dst]=min(delta);
  if best < -1e-12
   a(src)=a(src)-2*B(i,src);a(dst)=a(dst)+2*B(i,dst);counts(src)=counts(src)-1;counts(dst)=counts(dst)+1;
   B(:,src)=B(:,src)-S(:,i);B(:,dst)=B(:,dst)+S(:,i);y(i)=dst;changed=changed+1;
  end
 end
 moves=moves+changed;if changed==0,break;end
end
end
function checks=selftest()
rng(99);n=9;V=randn(n);B=affine(V);S=repair(V);
assert(max(abs(sum(S,2)-1))<1e-12&&min(S(:))>-1e-12&&norm(S-S','fro')<1e-12&&all(diag(S)==0));
E=(ones(n)-eye(n))/(n-1);T=affine(randn(n))-E;assert(abs(sum((V-B).*T,'all'))<1e-10);
o=struct('projectionMax',5000,'projectionTol',1e-11);[S,~,rej]=projectgraph(V,[],o);assert(~rej);
% Variational projection condition on independent feasible points.
for j=1:20,T=repair(randn(n));assert(sum((V-S).*(T-S),'all')<1e-7);end
y=mod((0:n-1)',3)+1;before=rcut(S,y,3);[y2,~]=labelsweep(S,y,3,50);assert(rcut(S,y2,3)<=before+1e-12);
% Exact label-move difference, including singleton prohibition.
na=sum(y==1);nb=sum(y==2);i=1;a=sum(S(y==1,y==1),'all');b=sum(S(y==2,y==2),'all');
delta=-(a-2*sum(S(i,y==1)))/(na-1)-(b+2*sum(S(i,y==2)))/(nb+1)+a/na+b/nb;
yp=y;yp(i)=2;assert(abs(rcut(S,yp,3)-before-delta)<1e-12);
% Cyclic tensor unfoldings must yield the same reconstruction objective.
G={rand(2,3,2),rand(2,4,2),rand(2,5,2)};X=rand(3,4,5);errs=zeros(1,3);
for q=1:3,[U,C,Z]=tm_unified_unfold(X,G,q);errs(q)=norm(Z-U*C,'fro')^2;end
assert(max(errs)-min(errs)<1e-10);
U=rand(9,4);Q=rand(4,7);C=rand(9,7)*Q';Q=Q*Q';L=eye(n)-S;d=randn(size(U));epsi=1e-6;
grad=U*Q-C+.3*L*U+.01*U;
num=(corecost(U+epsi*d,Q,C,L,.3,.01)-corecost(U-epsi*d,Q,C,L,.3,.01))/(2*epsi);
assert(abs(num-sum(grad.*d,'all'))<1e-6);
checks=struct('passed',true,'affineProjection',true,'feasibleRepair',true,'projectionVariational',true,'labelDelta',true,'tensorUnfolding',true,'coreGradient',true);
searchtest();
checks.swapDelta=true;checks.jointAcceptance=true;
fprintf('SELFTEST PASSED\n');
end

function candidates=swapcandidates(S,y,c)
% Exact change for symmetric zero-diagonal S; cluster cardinalities unchanged.
n=numel(y);counts=accumarray(y,1,[c,1]);B=zeros(n,c);
for r=1:c,B(:,r)=sum(S(:,y==r),2);end
candidates=zeros(n*(n-1)/2,3);pos=0;
for i=1:n-1
 js=find(y(i+1:n)~=y(i))+i;js=js(:);a=y(i);b=y(js);
 gainA=-2*B(i,a)+2*B(js,a)-2*S(i,js)';
 gainB=-2*B(sub2ind([n,c],js,b))+2*B(i,b)'-2*S(i,js)';
 delta=-gainA/counts(a)-gainB./counts(b);
 m=numel(js);candidates(pos+(1:m),:)=[delta,repmat(i,m,1),js];pos=pos+m;
end
candidates=sortrows(candidates(1:pos,:),[1,2,3]);
end
function [y,accepted]=swapsweep(S,y,c,budget)
accepted=0;
for step=1:budget
 candidates=swapcandidates(S,y,c);
 if isempty(candidates)||candidates(1,1)>=-1e-12,break;end
 i=candidates(1,2);j=candidates(1,3);yp=y;yp([i,j])=y([j,i]);
 before=rcut(S,y,c);after=rcut(S,yp,c);
 assert(abs(after-before-candidates(1,1))<1e-9,'Swap delta mismatch');
 if after>=before-1e-12,break;end
 y=yp;accepted=accepted+1;
end
end
function candidates=movecandidates(S,y,c)
n=numel(y);counts=accumarray(y,1,[c,1]);B=zeros(n,c);a=zeros(c,1);
for r=1:c,B(:,r)=sum(S(:,y==r),2);a(r)=sum(B(y==r,r));end
candidates=zeros(n*c,3);pos=0;
for i=1:n
 src=y(i);if counts(src)==1,continue;end
 delta=-(a(src)-2*B(i,src))/(counts(src)-1)-(a+2*B(i,:)')./(counts+1)+a(src)/counts(src)+a./counts;
 dst=setdiff((1:c)',src);m=numel(dst);candidates(pos+(1:m),:)=[delta(dst),repmat(i,m,1),dst];pos=pos+m;
end
candidates=sortrows(candidates(1:pos,:),[1,2,3]);
end
function [S,y,proposed,accepted,gain]=jointstep(S,y,H,Z,p,c,o)
% Candidates selected without truth; graph changes jointly with candidate labels.
mc=movecandidates(S,y,c);sc=swapcandidates(S,y,c);
mc=mc(1:min(o.jointMoves,size(mc,1)),:);sc=sc(1:min(o.jointSwaps,size(sc,1)),:);
base=qcost(S,y,H,Z,p,c);best=base;bestS=S;bestY=y;proposed=size(mc,1)+size(sc,1);
hd=p.alpha/4*tm_unified_distances(H);
for t=1:proposed
 yp=y;
 if t<=size(mc,1),yp(mc(t,2))=mc(t,3);
 else,j=t-size(mc,1);ids=sc(j,2:3);yp(ids)=y(fliplr(ids));end
 counts=accumarray(yp,1,[c,1]);assert(all(counts>0));
 d=hd+p.lambda*((1./counts(yp)+1./counts(yp)').*(yp~=yp'));
 V=(p.beta*(Z+Z')-d)/(2*(p.gamma+p.beta));
 [Sp,~,~]=projectgraph(V,S,o);v=qcost(Sp,yp,H,Z,p,c);
 if v<best-1e-10*max(1,abs(best)),best=v;bestS=Sp;bestY=yp;end
end
accepted=best<base-1e-10*max(1,abs(base));gain=base-best;
if accepted,S=bestS;y=bestY;end
end
function v=qcost(S,y,H,Z,p,c)
v=.5*p.alpha*sum(H.*((eye(size(S))-S)*H),'all')+p.gamma*norm(S,'fro')^2+p.beta*norm(S-Z,'fro')^2+2*p.lambda*rcut(S,y,c);
end
function searchtest()
rng(123);n=9;c=3;S=repair(randn(n));y=mod((0:n-1)',c)+1;
sc=swapcandidates(S,y,c);before=rcut(S,y,c);
for t=1:size(sc,1)
 yp=y;ids=sc(t,2:3);yp(ids)=y(fliplr(ids));assert(abs(rcut(S,yp,c)-before-sc(t,1))<1e-10);
end
mc=movecandidates(S,y,c);
for t=1:size(mc,1)
 yp=y;yp(mc(t,2))=mc(t,3);assert(abs(rcut(S,yp,c)-before-mc(t,1))<1e-10);
end
[yp,~]=swapsweep(S,y,c,10);assert(rcut(S,yp,c)<=before+1e-10);
H=rand(n,4);Z=tm_unified_simplex(rand(n));p=struct('alpha',.03,'gamma',.1,'beta',2,'lambda',.01);
o=struct('jointMoves',6,'jointSwaps',6,'projectionMax',2000,'projectionTol',1e-10);
[Sp,yp,~,~,~]=jointstep(S,y,H,Z,p,c,o);
assert(qcost(Sp,yp,H,Z,p,c)<=qcost(S,y,H,Z,p,c)+1e-10);
assert(max(abs(sum(Sp,2)-1))<1e-8&&min(Sp(:))>-1e-12&&max(abs(diag(Sp)))<1e-12);
end
