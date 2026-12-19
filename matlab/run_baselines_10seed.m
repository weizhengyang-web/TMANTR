function run_baselines_10seed(datasets, methods, opts)
% Unified 10-seed benchmark runner for all 9 comparison baselines with parpool
% parallelism, per-run atomic checkpointing, and exact runtime logging.
%
% Methods: {"K-means","NMF","GNMF","NTR-MU","GNTR-MU","HGNTR-MU","AGRNTR","R-CDC","N-DSC"}
% Usage:
%   run_baselines_10seed({'Yale','ORL','GT','Faces94','COIL20','COIL100_first20'})
%   run_baselines_10seed('Yale', {}, struct('workers', 6))

if nargin < 1 || isempty(datasets)
    datasets = {'Yale','ORL','GT','Faces94','COIL20','COIL100_first20'};
elseif ischar(datasets) || isstring(datasets)
    datasets = {char(datasets)};
end
if nargin < 2 || isempty(methods)
    methods = {'K-means','NMF','GNMF','NTR-MU','GNTR-MU','HGNTR-MU','AGRNTR','R-CDC','N-DSC'};
end
if nargin < 3 || isempty(opts), opts = struct(); end

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
if ~isfield(opts,'search'), opts.search = false; end
opts.presets = jsondecode(fileread(fullfile(root,'configs','baselines.json')));
if ~isfield(opts, 'dataDir'),     opts.dataDir = fullfile(root, 'data'); end
if ~isfield(opts, 'outDir'),      opts.outDir  = fullfile(root, 'results', 'baselines_10seed'); end
if ~isfield(opts, 'seeds'),       opts.seeds   = 1:10; end
if ~isfield(opts, 'screenSeeds'), opts.screenSeeds = 1:3; end
if ~isfield(opts, 'workers'),     opts.workers = 1; end
if ~isfield(opts, 'forceRerun'),  opts.forceRerun = false; end

coreDir   = fullfile(here, 'core');
baseDir   = fullfile(here, 'baselines');
rcdcDir = fullfile(root,'third_party','R-CDC-and-N-DSC');
rcdcFuns  = fullfile(rcdcDir, 'funs');
if ~isfolder(rcdcFuns), rcdcFuns = rcdcDir; end

% Prepare parfor-safe randomized R-CDC & N-DSC wrappers once (no csvwrite contention)
wrapDir = fullfile(opts.outDir, '_generated_rcdc_wrappers');
if ~isfolder(wrapDir), mkdir(wrapDir); end
spectral = any(ismember(methods,{'R-CDC','N-DSC'}));
if spectral
assert(isfile(fullfile(rcdcFuns,'work.m')), 'Install R-CDC-and-N-DSC per README first.');
build_spectral_wrapper(rcdcFuns, 'work_Ratio', 'tmantr_rand_rcdc', wrapDir);
build_spectral_wrapper(rcdcFuns, 'work',       'tmantr_rand_ndsc', wrapDir);

% Path setup on client (add core/baselines/wrapDir LAST so they take highest priority)
addpath(genpath(rcdcFuns));
end
addpath(coreDir);
addpath(baseDir);
addpath(wrapDir);

% Start parallel pool once across all datasets
if opts.workers > 1
    pool = gcp('nocreate');
    if isempty(pool)
        pool = parpool('Processes', opts.workers);
    elseif pool.NumWorkers ~= opts.workers
        error('Choose a worker count matching the active pool or close that pool first.');
    end
    pctRunOnAll('maxNumCompThreads(2);');
    if spectral, pctRunOnAll(['addpath(genpath(''' esc_path(rcdcFuns) '''));']); end
    pctRunOnAll(['addpath(''' esc_path(coreDir) ''');']);
    pctRunOnAll(['addpath(''' esc_path(baseDir) ''');']);
    pctRunOnAll(['addpath(''' esc_path(wrapDir) ''');']);
end

for di = 1:numel(datasets)
    dsName = char(datasets{di});
    run_dataset_baselines(dsName, methods, opts);
end
end

function run_dataset_baselines(datasetName, methods, opts)
dsInfo = get_ds_spec(datasetName);
d = load(fullfile(opts.dataDir, dsInfo.file), 'fea', 'gnd');
X = double(d.fea);
truth = d.gnd(:);
n = numel(truth);
c = numel(unique(truth));
vectors = reshape(X, [], n);

outDir = fullfile(opts.outDir, datasetName);
if ~isfolder(outDir), mkdir(outDir); end

fprintf('\n==============================================================\n');
fprintf('Unified 10-Seed Baselines: %s (n=%d, c=%d, workers=%d)\n', datasetName, n, c, opts.workers);
fprintf('==============================================================\n');

for mi = 1:numel(methods)
    mName = char(methods{mi});
    safeName = strrep(mName, '-', '_');
    sumFile = fullfile(outDir, [safeName '_summary.csv']);
    runFile = fullfile(outDir, [safeName '_runs.csv']);
    cfgFile = fullfile(outDir, [safeName '_best_cfg.json']);
    if isfile(sumFile) && isfile(runFile) && isfile(cfgFile) && ~opts.forceRerun
        tbl = readtable(sumFile, 'TextType', 'string');
        fprintf('  [Resume] %-10s ACC=%5.2f+-%4.2f | NMI=%5.2f+-%4.2f | ARI=%5.2f+-%4.2f | Time=%.2fs\n', ...
            mName, tbl.ACC_mean(1), tbl.ACC_std(1), tbl.NMI_mean(1), tbl.NMI_std(1), tbl.ARI_mean(1), tbl.ARI_std(1), tbl.Sec_mean(1));
        continue;
    end

    cacheRoot = fullfile(outDir, 'cache', safeName);
    if ~isfolder(cacheRoot), mkdir(cacheRoot); end
    t0 = tic;

    if ~opts.search
        bestCfg = opts.presets.(datasetName).(safeName);
        if isfield(bestCfg,'r'), bestCfg.r = bestCfg.r(:)'; end
        [runs, summary] = eval_baseline_final(mName, datasetName, X, vectors, truth, c, bestCfg, opts.seeds, cacheRoot, opts);
    else
    switch mName
        case {'K-means', 'NMF'}
            bestCfg = struct();
            [runs, summary] = eval_baseline_final(mName, datasetName, X, vectors, truth, c, bestCfg, opts.seeds, cacheRoot, opts);

        case 'GNMF'
            grid = {};
            for k = [3, 5, 10, 15]
                for lam = [0.01, 0.1, 1, 10, 100]
                    grid{end+1} = struct('k', k, 'lambda', lam); %#ok<AGROW>
                end
            end
            bestCfg = screen_grid_parallel(mName, X, vectors, truth, c, grid, opts.screenSeeds, fullfile(cacheRoot, 'screen'), opts);
            [runs, summary] = eval_baseline_final(mName, datasetName, X, vectors, truth, c, bestCfg, opts.seeds, cacheRoot, opts);

        case 'NTR-MU'
            grid = {};
            for r = [2, 3, 4, 5, 8]
                grid{end+1} = struct('r', make_rank(dsInfo, r)); %#ok<AGROW>
            end
            bestCfg = screen_grid_parallel(mName, X, vectors, truth, c, grid, opts.screenSeeds, fullfile(cacheRoot, 'screen'), opts);
            [runs, summary] = eval_baseline_final(mName, datasetName, X, vectors, truth, c, bestCfg, opts.seeds, cacheRoot, opts);

        case {'GNTR-MU', 'HGNTR-MU'}
            grid = {};
            baseR = make_rank(dsInfo, 3);
            for k = [3, 5, 10, 15]
                for beta = [0.01, 0.1, 1, 10, 100]
                    grid{end+1} = struct('r', baseR, 'k', k, 'beta', beta); %#ok<AGROW>
                end
            end
            bestCfg = screen_grid_parallel(mName, X, vectors, truth, c, grid, opts.screenSeeds, fullfile(cacheRoot, 'screen'), opts);
            [runs, summary] = eval_baseline_final(mName, datasetName, X, vectors, truth, c, bestCfg, opts.seeds, cacheRoot, opts);

        case 'AGRNTR'
            baseR = make_rank(dsInfo, 3);
            if n <= 450
                % Full 2-stage grid on small datasets (Yale, ORL)
                grid1 = {};
                for alpha = [0.003, 0.01, 0.1]
                    for gamma = [0.1, 1, 10]
                        for lam = [0.1, 1, 10]
                            grid1{end+1} = struct('r', baseR, 'k', 10, 'alpha', alpha, 'gamma', gamma, 'lambda', lam); %#ok<AGROW>
                        end
                    end
                end
                best1 = screen_grid_parallel(mName, X, vectors, truth, c, grid1, opts.screenSeeds, fullfile(cacheRoot, 'screen_s1'), opts);
                grid2 = {};
                for k = [5, 10, 15]
                    cand = best1; cand.k = k;
                    grid2{end+1} = cand; %#ok<AGROW>
                end
                bestCfg = screen_grid_parallel(mName, X, vectors, truth, c, grid2, opts.screenSeeds, fullfile(cacheRoot, 'screen_s2'), opts);
            else
                % Coordinate screening starting from AGRNTR paper defaults (alpha=0.003, gamma=10, lambda=1, k=10)
                curA = struct('r', baseR, 'k', 10, 'alpha', 0.003, 'gamma', 10, 'lambda', 1);
                gA = {}; for a = [0.003, 0.01, 0.1], tmp = curA; tmp.alpha = a; gA{end+1} = tmp; end %#ok<AGROW>
                curA = screen_grid_parallel(mName, X, vectors, truth, c, gA, opts.screenSeeds, fullfile(cacheRoot, 'screen_alpha'), opts);
                gG = {}; for g = [0.1, 1, 10], tmp = curA; tmp.gamma = g; gG{end+1} = tmp; end %#ok<AGROW>
                curA = screen_grid_parallel(mName, X, vectors, truth, c, gG, opts.screenSeeds, fullfile(cacheRoot, 'screen_gamma'), opts);
                gL = {}; for l = [0.1, 1, 10], tmp = curA; tmp.lambda = l; gL{end+1} = tmp; end %#ok<AGROW>
                curA = screen_grid_parallel(mName, X, vectors, truth, c, gL, opts.screenSeeds, fullfile(cacheRoot, 'screen_lambda'), opts);
                gK = {}; for k = [5, 10, 15], tmp = curA; tmp.k = k; gK{end+1} = tmp; end %#ok<AGROW>
                bestCfg = screen_grid_parallel(mName, X, vectors, truth, c, gK, opts.screenSeeds, fullfile(cacheRoot, 'screen_k'), opts);
            end
            [runs, summary] = eval_baseline_final(mName, datasetName, X, vectors, truth, c, bestCfg, opts.seeds, cacheRoot, opts);

        case {'R-CDC', 'N-DSC'}
            ks = [5, 10, 15, 20, 25, 30];
            lams = 10.^(-4:4);
            grid = {};
            for k = ks
                for lam = lams
                    grid{end+1} = struct('k', k, 'lambda', lam); %#ok<AGROW>
                end
            end
            bestCfg = screen_grid_parallel(mName, X, vectors, truth, c, grid, opts.screenSeeds, fullfile(cacheRoot, 'screen'), opts);
            [runs, summary] = eval_baseline_final(mName, datasetName, X, vectors, truth, c, bestCfg, opts.seeds, cacheRoot, opts);

        otherwise
            error('Unknown method: %s', mName);
    end

    end
    writetable(runs, runFile);
    writetable(summary, sumFile);
    fid = fopen(cfgFile, 'w');
    fprintf(fid, '%s\n', jsonencode(bestCfg, 'PrettyPrint', true));
    fclose(fid);
    fprintf('  [Done %6.1fs] %-10s ACC=%5.2f+-%4.2f | NMI=%5.2f+-%4.2f | ARI=%5.2f+-%4.2f | Time=%.2fs\n', ...
        toc(t0), mName, summary.ACC_mean, summary.ACC_std, summary.NMI_mean, summary.NMI_std, ...
        summary.ARI_mean, summary.ARI_std, summary.Sec_mean);
end
end

function bestCfg = screen_grid_parallel(mName, X, vectors, truth, c, grid, seeds, cacheDir, opts)
if ~isfolder(cacheDir), mkdir(cacheDir); end
nCfg = numel(grid);
nS = numel(seeds);
nJobs = nCfg * nS;
jobC = zeros(nJobs, 1);
jobS = zeros(nJobs, 1);
pos = 0;
for ci = 1:nCfg
    for si = 1:nS
        pos = pos + 1;
        jobC(pos) = ci;
        jobS(pos) = seeds(si);
    end
end

% Precompute PKN graphs once per unique k for R-CDC / N-DSC to avoid redundant work during screening
preA = containers.Map('KeyType', 'double', 'ValueType', 'any');
if strcmp(mName, 'R-CDC') || strcmp(mName, 'N-DSC')
    uk = unique(cellfun(@(g) g.k, grid));
    for ki = 1:numel(uk)
        Ak = constructW_PKN(vectors, uk(ki));
        preA(uk(ki)) = 0.5 * (Ak + Ak');
    end
end
% Convert map to cell indexed by cfg for clean parfor broadcast
cfgA = cell(nCfg, 1);
if strcmp(mName, 'R-CDC') || strcmp(mName, 'N-DSC')
    for ci = 1:nCfg
        cfgA{ci} = preA(grid{ci}.k);
    end
end

forceRerun = opts.forceRerun;
resMat = nan(nJobs, 5);
if opts.workers > 1
    parfor j = 1:nJobs
        ci = jobC(j);
        sd = jobS(j);
        cfg = grid{ci};
        cFile = fullfile(cacheDir, sprintf('c%03d_s%02d.mat', ci, sd));
        loaded = false;
        out = nan(1, 5);
        if isfile(cFile) && ~forceRerun
            tmp = load(cFile, 'out');
            if numel(tmp.out) == 5
                out = tmp.out;
                loaded = true;
            end
        end
        if ~loaded
            out = eval_single_run(mName, X, vectors, truth, c, cfg, sd, cfgA{ci});
            save_atomic(cFile, out);
        end
        resMat(j, :) = out;
    end
else
    for j = 1:nJobs
        ci = jobC(j);
        sd = jobS(j);
        cfg = grid{ci};
        cFile = fullfile(cacheDir, sprintf('c%03d_s%02d.mat', ci, sd));
        loaded = false;
        out = nan(1, 5);
        if isfile(cFile) && ~forceRerun
            tmp = load(cFile, 'out');
            if numel(tmp.out) == 5
                out = tmp.out;
                loaded = true;
            end
        end
        if ~loaded
            out = eval_single_run(mName, X, vectors, truth, c, cfg, sd, cfgA{ci});
            save_atomic(cFile, out);
        end
        resMat(j, :) = out;
    end
end

bestACC = -Inf; bestNMI = -Inf; bestCfg = grid{1};
for ci = 1:nCfg
    sub = resMat(jobC == ci, :);
    if any(isnan(sub(:, 1))), continue; end
    mACC = mean(sub(:, 1));
    mNMI = mean(sub(:, 2));
    if mACC > bestACC || (abs(mACC - bestACC) < 1e-12 && mNMI > bestNMI)
        bestACC = mACC;
        bestNMI = mNMI;
        bestCfg = grid{ci};
    end
end
end

function [runsTbl, sumTbl] = eval_baseline_final(mName, dsName, X, vectors, truth, c, cfg, seeds, cacheRoot, opts)
finCache = fullfile(cacheRoot, 'final_10seed');
if ~isfolder(finCache), mkdir(finCache); end
nS = numel(seeds);
vals = nan(nS, 5);
forceRerun = opts.forceRerun;

if opts.workers > 1
    parfor si = 1:nS
        sd = seeds(si);
        cFile = fullfile(finCache, sprintf('s%02d.mat', sd));
        loaded = false;
        out = nan(1, 5);
        if isfile(cFile) && ~forceRerun
            tmp = load(cFile, 'out');
            if numel(tmp.out) == 5
                out = tmp.out;
                loaded = true;
            end
        end
        if ~loaded
            % For final timing of R-CDC/N-DSC, pass [] so graph construction time is included fairly!
            out = eval_single_run(mName, X, vectors, truth, c, cfg, sd, []);
            save_atomic(cFile, out);
        end
        vals(si, :) = out;
    end
else
    for si = 1:nS
        sd = seeds(si);
        cFile = fullfile(finCache, sprintf('s%02d.mat', sd));
        loaded = false;
        out = nan(1, 5);
        if isfile(cFile) && ~forceRerun
            tmp = load(cFile, 'out');
            if numel(tmp.out) == 5
                out = tmp.out;
                loaded = true;
            end
        end
        if ~loaded
            out = eval_single_run(mName, X, vectors, truth, c, cfg, sd, []);
            save_atomic(cFile, out);
        end
        vals(si, :) = out;
    end
end

runsTbl = table(repmat(string(dsName), nS, 1), repmat(string(mName), nS, 1), seeds(:), ...
    vals(:,1), vals(:,2), vals(:,3), vals(:,4), vals(:,5), vals(:,4) + vals(:,5), ...
    'VariableNames', {'Dataset','Method','Seed','ACC','NMI','ARI','TrainSec','EvalSec','TotalSec'});
sdFn = @(col) std_safe(vals(:, col));
sumTbl = table(string(dsName), string(mName), nS, ...
    mean(vals(:,1)), sdFn(1), mean(vals(:,2)), sdFn(2), mean(vals(:,3)), sdFn(3), ...
    mean(vals(:,4)), mean(vals(:,5)), mean(vals(:,4) + vals(:,5)), ...
    'VariableNames', {'Dataset','Method','NumSeeds','ACC_mean','ACC_std','NMI_mean','NMI_std', ...
    'ARI_mean','ARI_std','TrainSec_mean','EvalSec_mean','Sec_mean'});
end

function out = eval_single_run(mName, X, vectors, truth, c, cfg, seed, precomputedA)
n = numel(truth);
rng(seed, 'twister');
tTrain = tic;
switch mName
    case 'K-means'
        rep = vectors';
        trainSec = 0;
        tEval = tic;
        pred = tm_cluster(rep, c);
        evalSec = toc(tEval);
    case 'NMF'
        [~, code] = nmf_kl_fit(vectors, c);
        rep = code';
        trainSec = toc(tTrain);
        tEval = tic;
        pred = tm_cluster(rep, c);
        evalSec = toc(tEval);
    case 'GNMF'
        [~, rep] = GNMF(vectors, c, cfg.k, cfg.lambda);
        trainSec = toc(tTrain);
        tEval = tic;
        pred = tm_cluster(rep, c);
        evalSec = toc(tEval);
    case 'NTR-MU'
        [~, ~, rep] = ntr_mu(X, cfg.r, sparse(n, n), 0);
        trainSec = toc(tTrain);
        tEval = tic;
        pred = tm_cluster(rep, c);
        evalSec = toc(tEval);
    case 'GNTR-MU'
        W = ntr_graph(X, cfg.k);
        [~, ~, rep] = ntr_mu(X, cfg.r, W, cfg.beta);
        trainSec = toc(tTrain);
        tEval = tic;
        pred = tm_cluster(rep, c);
        evalSec = toc(tEval);
    case 'HGNTR-MU'
        W = build_hypergraph_affinity(vectors', cfg.k);
        [~, ~, rep] = ntr_mu(X, cfg.r, W, cfg.beta);
        trainSec = toc(tTrain);
        tEval = tic;
        pred = tm_cluster(rep, c);
        evalSec = toc(tEval);
    case 'AGRNTR'
        cores = agrntr_fast(X, cfg.r, cfg.k, c, 1, cfg.lambda, cfg.alpha, cfg.gamma);
        rep = reshape(permute(cores{end}, [2 1 3]), n, []);
        trainSec = toc(tTrain);
        tEval = tic;
        pred = tm_cluster(rep, c);
        evalSec = toc(tEval);
    case 'R-CDC'
        if isempty(precomputedA)
            A = constructW_PKN(vectors, cfg.k);
            A = 0.5 * (A + A');
        else
            A = precomputedA;
        end
        pred = tmantr_rand_rcdc(A, c, 100, cfg.lambda);
        trainSec = toc(tTrain);
        evalSec = 0;
    case 'N-DSC'
        if isempty(precomputedA)
            A = constructW_PKN(vectors, cfg.k);
            A = 0.5 * (A + A');
        else
            A = precomputedA;
        end
        pred = tmantr_rand_ndsc(A, c, 100, cfg.lambda);
        trainSec = toc(tTrain);
        evalSec = 0;
    otherwise
        error('Unknown method: %s', mName);
end
sc = tm_metrics(truth, pred);
out = [sc(1), sc(2), sc(3), trainSec, evalSec];
end

function build_spectral_wrapper(rcdcFuns, origName, localName, outDir)
src = fileread(fullfile(rcdcFuns, [origName '.m']));
src = regexprep(src, ['\<' origName '\s*\('], [localName '('], 'once');
src = regexprep(src, 'F\s*=\s*n2hi\s*\(\s*A\s*,\s*c\s*\)\s*;', ...
    ['p=randperm(size(A,1)); lab=zeros(size(A,1),1); ' ...
     'lab(p)=mod(0:size(A,1)-1,c)+1; F=sparse(1:size(A,1),lab,1,size(A,1),c);'], 'once');
% Remove disk CSV dump so parfor workers never collide or waste I/O
src = regexprep(src, 'csvwrite\s*\([^\n]*\)\s*;', '% skipped csvwrite;');
outFile = fullfile(outDir, [localName '.m']);
fid = fopen(outFile, 'w');
fprintf(fid, '%s', src);
fclose(fid);
end

function W = build_hypergraph_affinity(Xrows, k)
% Standard kNN hypergraph affinity W = H * W_e * D_e^{-1} * H' (zero diagonal)
% so L_H = diag(sum(W,2)) - W matches Zhou (2006) / Zhao (2022) HGNTR-MU.
n = size(Xrows, 1);
D2 = tm_unified_distances(Xrows);
D2(1:n+1:end) = Inf;
[ds, ord] = sort(D2, 2, 'ascend');
sigma2 = mean(ds(:, 1:k), 'all');
if sigma2 <= 0, sigma2 = 1; end
rows = repmat((1:n)', 1, k + 1);
cols = [(1:n)', ord(:, 1:k)];
H = sparse(rows(:), cols(:), 1, n, n);
de = full(sum(H, 1))';
we = sum(exp(-ds(:, 1:k) / max(sigma2, 1e-12)), 2);
W = H * spdiags(we ./ max(de, 1), 0, n, n) * H';
W = 0.5 * (W + W');
W(1:n+1:end) = 0;
W = sparse(W);
end

function save_atomic(cFile, out)
tmpFile = [cFile '.tmp_' char(java.util.UUID.randomUUID()) '.mat'];
save(tmpFile, 'out');
movefile(tmpFile, cFile, 'f');
end

function s = esc_path(p)
s = strrep(p, '''', '''''');
end

function s = std_safe(v)
if numel(v) <= 1, s = 0; else, s = std(v, 0); end
end

function r = make_rank(info, inner)
if info.order == 3
    r = [info.endPair(1), inner, info.endPair(2)];
else
    r = [info.endPair(1), inner, inner, info.endPair(2)];
end
end

function info = get_ds_spec(name)
switch name
    case 'Yale',            info = struct('file','Yale.mat','order',3,'endPair',[3, 5]);
    case 'ORL',             info = struct('file','ORL.mat','order',3,'endPair',[4, 10]);
    case 'GT',              info = struct('file','GT.mat','order',4,'endPair',[2, 25]);
    case 'Faces94',         info = struct('file','Faces94.mat','order',4,'endPair',[3, 24]);
    case 'COIL20',          info = struct('file','COIL20.mat','order',3,'endPair',[4, 5]);
    case 'COIL100_first20', info = struct('file','COIL100_first20.mat','order',4,'endPair',[4, 5]);
    otherwise, error('Unknown dataset: %s', name);
end
end
