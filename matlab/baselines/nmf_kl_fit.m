function [W,H,info]=nmf_kl_fit(X,r,opts)
% Lee & Seung, Nature 1999, equation (2) and Figure 2.
% X: features by samples. W columns have unit sum; H: r by samples.
arguments
    X double
    r (1,1) double {mustBeInteger,mustBePositive}
    opts.MaxIter (1,1) double = 1000
    opts.Tolerance (1,1) double = 1e-5
    opts.Verbose (1,1) logical = false
end
assert(all(isfinite(X(:)))&&all(X(:)>=0));
[m,n]=size(X); W=rand(m,r); W=W./sum(W,1);
H=rand(r,n)*(2*sum(X(:))/(n*r));
positive=X>0; xlogx=sum(X(positive).*log(X(positive))); sx=sum(X(:));
Y=W*H; history=zeros(opts.MaxIter+1,1); history(1)=kl(Y);
stopped=false;
for it=1:opts.MaxIter
    % Figure 2: W multiplicative update, column normalization, H update.
    W=W.*((X./max(Y,realmin))*H');
    W=W./max(sum(W,1),realmin);
    Y=W*H;
    H=H.*(W'*(X./max(Y,realmin)));
    Y=W*H; history(it+1)=kl(Y);
    relative=abs(history(it+1)-history(it))/max(abs(history(it)),eps);
    if opts.Verbose && mod(it,100)==0
        fprintf('  iteration=%d KL=%.9g relative=%.4g\n',it,history(it+1),relative);
    end
    if it>=10 && relative<opts.Tolerance, stopped=true; break; end
end
info=struct('objective',history(1:it+1),'nIter',it,'stoppedByTolerance',stopped, ...
    'lastRelativeChange',relative,'loss','generalized KL divergence', ...
    'normalization','W columns sum to one inside each iteration', ...
    'initialization','W=rand normalized by column sum; H=rand times twice mean sample mass/r');
    function value=kl(reconstruction)
        value=xlogx-sum(X(:).*log(max(reconstruction(:),realmin)))-sx+sum(reconstruction(:));
    end
end
