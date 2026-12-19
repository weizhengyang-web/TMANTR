function run_param_sensitivity_1d(datasets, opts)
% 10-seed 1D hyperparameter sensitivity sweep centered strictly at each dataset's
% final best_config.json winner for all 7 remaining parameters:
%   k, nu, gamma, lambda, alpha, beta, xi
% (Combined with existing 10-seed rank_10seed and stage8_M0_sensitivity_10seed,
% this provides complete 10-seed sensitivity curves for all 9 hyperparameters.)
%
% Deduplicates identical configs (including the shared center config across all 7 sweeps)
% and uses per-run atomic checkpointing so reboots never lose completed runs.

if nargin < 1 || isempty(datasets)
    datasets = {'Yale', 'ORL', 'GT', 'Faces94', 'COIL20', 'COIL100_first20'};
elseif ischar(datasets) || isstring(datasets)
    datasets = {char(datasets)};
end
if nargin < 2 || isempty(opts), opts = struct(); end

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(here, 'core'));

if ~isfield(opts, 'dataDir'),    opts.dataDir = fullfile(root, 'data'); end
if ~isfield(opts, 'outDir'),     opts.outDir  = fullfile(root, 'results', 'routeA_10seed'); end
if ~isfield(opts, 'workers'),    opts.workers = 1; end
if ~isfield(opts, 'seeds'),      opts.seeds   = 1:10; end
if ~isfield(opts, 'maxIter'),    opts.maxIter = 100; end
if ~isfield(opts, 'forceRerun'), opts.forceRerun = false; end

% Unified grids matching run_complete_search.m (non-degenerate protocol)
paramGrids = {
    'k',      [3, 5, 10, 15, 20, 30];
    'nu',     [0.001, 0.01, 0.1, 1];
    'gamma',  [1e-4, 1e-3, 1e-2, 1e-1, 1];
    'lambda', [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000];
    'alpha',  [0.001, 0.01, 0.03, 0.1, 0.3];
    'beta',   [0.1, 0.5, 2, 5, 10];
    'xi',     [0.001, 0.003, 0.01, 0.03, 0.1];
};

% Initialize parallel pool once across all datasets
if opts.workers > 1
    pool = gcp('nocreate');
    if isempty(pool)
        pool = parpool('Processes', opts.workers);
    elseif pool.NumWorkers ~= opts.workers
        error('Choose a worker count matching the active pool or close that pool first.');
    end
    pctRunOnAll('maxNumCompThreads(2);');
    pctRunOnAll(['addpath(''' strrep(fullfile(here, 'core'), '''', '''''') ''');']);
end

for di = 1:numel(datasets)
    dsName = char(datasets{di});
    run_one_dataset(dsName, paramGrids, opts);
end
end

function run_one_dataset(dsName, paramGrids, opts)
dsDir = fullfile(opts.outDir, dsName);
bestFile = fullfile(dsDir, 'best_config.json');
assert(isfile(bestFile), 'Missing %s — run run_complete_search first.', bestFile);
best = jsondecode(fileread(bestFile));
baseCfg = best.config;
baseCfg.r = baseCfg.r(:)';

rawFile = fullfile(dsDir, 'param_sens_1d_10seed_runs.csv');
sumFile = fullfile(dsDir, 'param_sens_1d_10seed_summary.csv');
if isfile(rawFile) && isfile(sumFile) && ~opts.forceRerun
    fprintf('\n[Skip] %s: %s already exists.\n', dsName, sumFile);
    return;
end

dsInfo = get_ds_info(dsName);
d = load(fullfile(opts.dataDir, dsInfo.file), 'fea', 'gnd');
X = double(d.fea);
truth = d.gnd(:);
c = numel(unique(truth));
sameClass = (truth == truth');

% Build full list of (paramName, paramVal) sweep entries and deduplicate configs
entries = struct('paramName', {}, 'paramVal', {}, 'isCenter', {}, 'uniqIdx', {});
uniqCfgs = {};
uniqKeys = {};
for pi = 1:size(paramGrids, 1)
    pName = paramGrids{pi, 1};
    pVals = paramGrids{pi, 2};
    centerVal = baseCfg.(pName);
    % Ensure centerVal is included even if outside default grid (safety)
    if ~any(abs(pVals - centerVal) <= 1e-12 * max(1, abs(centerVal)))
        pVals = sort([pVals, centerVal]);
    end
    for vi = 1:numel(pVals)
        val = pVals(vi);
        cfg = baseCfg;
        cfg.(pName) = val;
        key = cfg_key(cfg);
        uid = find(strcmp(uniqKeys, key), 1);
        if isempty(uid)
            uniqCfgs{end+1} = cfg; %#ok<AGROW>
            uniqKeys{end+1} = key; %#ok<AGROW>
            uid = numel(uniqCfgs);
        end
        isCtr = abs(val - centerVal) <= 1e-12 * max(1, abs(centerVal));
        entries(end+1) = struct('paramName', pName, 'paramVal', val, 'isCenter', isCtr, 'uniqIdx', uid); %#ok<AGROW>
    end
end

nUniq = numel(uniqCfgs);
seeds = opts.seeds;
nSeeds = numel(seeds);
nJobs = nUniq * nSeeds;
jobU = zeros(nJobs, 1);
jobS = zeros(nJobs, 1);
pos = 0;
for ui = 1:nUniq
    for si = 1:nSeeds
        pos = pos + 1;
        jobU(pos) = ui;
        jobS(pos) = seeds(si);
    end
end

cacheDir = fullfile(dsDir, 'cache', 'param_sens_1d_10seed');
if ~isfolder(cacheDir), mkdir(cacheDir); end

fprintf('\n==============================================================\n');
fprintf('1D Sensitivity (10-Seed, 7 Params): %s | %d sweep pts -> %d unique cfgs x %d seeds = %d runs\n', ...
    dsName, numel(entries), nUniq, nSeeds, nJobs);
fprintf('Center: k=%d nu=%.4g g=%.4g l=%.4g a=%.4g b=%.4g xi=%.4g M0=%d R=%s\n', ...
    baseCfg.k, baseCfg.nu, baseCfg.gamma, baseCfg.lambda, baseCfg.alpha, baseCfg.beta, baseCfg.xi, baseCfg.M0, mat2str(baseCfg.r));
fprintf('==============================================================\n');

initGraph = best.initGraph;
initY = best.initY;
initPropSteps = 50;
maxIter = opts.maxIter;
forceRerun = opts.forceRerun;

resMat = zeros(nJobs, 11);
tStart = tic;
if opts.workers > 1
    limit = opts.workers; if limit==1, limit=0; end
    parfor (j = 1:nJobs, limit)
        ui = jobU(j);
        sd = jobS(j);
        cfg = uniqCfgs{ui};
        cFile = fullfile(cacheDir, sprintf('u%03d_s%02d.mat', ui, sd));
        loaded = false;
        out = zeros(1, 11);
        if isfile(cFile) && ~forceRerun
            tmp = load(cFile, 'out');
            if numel(tmp.out) == 11
                out = tmp.out;
                loaded = true;
            end
        end
        if ~loaded
            out = eval_one(X, truth, sameClass, c, cfg, sd, maxIter, initGraph, initY, initPropSteps);
            save_atomic(cFile, out);
        end
        resMat(j, :) = out;
    end
else
    for j = 1:nJobs
        ui = jobU(j);
        sd = jobS(j);
        cfg = uniqCfgs{ui};
        cFile = fullfile(cacheDir, sprintf('u%03d_s%02d.mat', ui, sd));
        loaded = false;
        out = zeros(1, 11);
        if isfile(cFile) && ~forceRerun
            tmp = load(cFile, 'out');
            if numel(tmp.out) == 11
                out = tmp.out;
                loaded = true;
            end
        end
        if ~loaded
            out = eval_one(X, truth, sameClass, c, cfg, sd, maxIter, initGraph, initY, initPropSteps);
            save_atomic(cFile, out);
        end
        resMat(j, :) = out;
    end
end
elapsed = toc(tStart);
fprintf('[%s] 1D sensitivity finished (%d unique runs) in %.1fs (%.2f min)\n', dsName, nJobs, elapsed, elapsed/60);

% Expand deduplicated results back onto all 7 parameter sweep entries
nEntries = numel(entries);
rawRows = cell(nEntries * nSeeds, 1);
sumRows = cell(nEntries, 1);
rPos = 0;
for ei = 1:nEntries
    ent = entries(ei);
    ui = ent.uniqIdx;
    cfg = uniqCfgs{ui};
    idx = (jobU == ui);
    sub = resMat(idx, :);
    subSeeds = jobS(idx);
    for si = 1:nSeeds
        rPos = rPos + 1;
        v = sub(si, :);
        rawRows{rPos} = table(string(dsName), string(ent.paramName), ent.paramVal, ent.isCenter, subSeeds(si), ...
            cfg.k, cfg.nu, cfg.gamma, cfg.lambda, cfg.alpha, cfg.beta, cfg.xi, cfg.M0, string(mat2str(cfg.r)), ...
            v(1), v(2), v(3), v(4), v(5), v(6), v(7), v(8), v(9), v(10), v(11), ...
            'VariableNames', {'Dataset','ParamName','ParamVal','IsCenter','Seed', ...
            'k','nu','gamma','lambda','alpha','beta','xi','M0','R', ...
            'InitACC','ACC','NMI','ARI','Iterations','TotalLabelChanges','Seconds','IntraS','MaxDiagS','EffDegRatio','NnzRatio'});
    end
    sumRows{ei} = table(string(dsName), string(ent.paramName), ent.paramVal, ent.isCenter, nSeeds, ...
        mean(sub(:,1)), mean(sub(:,2)), std(sub(:,2), 0), mean(sub(:,3)), std(sub(:,3), 0), ...
        mean(sub(:,4)), std(sub(:,4), 0), mean(sub(:,5)), mean(sub(:,6)), mean(sub(:,7)), ...
        mean(sub(:,8)), max(sub(:,9)), mean(sub(:,10)), mean(sub(:,11)), ...
        'VariableNames', {'Dataset','ParamName','ParamVal','IsCenter','NumSeeds', ...
        'InitACC_mean','ACC_mean','ACC_std','NMI_mean','NMI_std', ...
        'ARI_mean','ARI_std','Iter_mean','Chg_mean','Sec_mean', ...
        'IntraS_mean','MaxDiagS','EffDegRatio_mean','NnzRatio_mean'});
end

rawTbl = vertcat(rawRows{:});
sumTbl = vertcat(sumRows{:});
writetable(rawTbl, rawFile);
writetable(sumTbl, sumFile);

% Print compact per-parameter span summary
for pi = 1:size(paramGrids, 1)
    pName = paramGrids{pi, 1};
    subT = sumTbl(sumTbl.ParamName == string(pName), :);
    fprintf('  %-6s: ACC range [%5.2f, %5.2f] (span=%4.2f) | center(%.4g)=%5.2f+-%.2f\n', ...
        pName, min(subT.ACC_mean), max(subT.ACC_mean), max(subT.ACC_mean)-min(subT.ACC_mean), ...
        baseCfg.(pName), subT.ACC_mean(subT.IsCenter), subT.ACC_std(subT.IsCenter));
end
end

function out = eval_one(X, truth, sameClass, c, cfg, seed, maxIter, initGraph, initY, initPropSteps)
p = struct('alpha', cfg.alpha, 'beta', cfg.beta, 'gamma', cfg.gamma, ...
    'nu', cfg.nu, 'lambda', cfg.lambda, 'xi', cfg.xi, 'rho', 1.0);
o = struct('maxIter', maxIter, 'tol', 1e-6, 'stableRounds', 5, 'mode', 'baseline', ...
    'initStarts', cfg.M0, 'initScans', 50, 'labelScans', 10, ...
    'initGraph', initGraph, 'initY', initY, 'initPropSteps', initPropSteps, ...
    'projector', 'newton', 'verbose', false);
rng(seed, 'twister');
t0 = tic;
res = tm_direct_train(X, cfg.r, cfg.k, c, p, o);
sec = toc(t0);
sc0 = tm_metrics(truth, res.initialLabels);
sc1 = tm_metrics(truth, res.labels);
intraS = sum(res.S(sameClass)) / sum(res.S(:));
n = size(res.S, 1);
effDegRatio = (1.0 / max(mean(sum(res.S.^2, 2)), 1e-12)) / max(n - 1, 1);
nnzRatio = nnz(res.S > 1e-6) / max(n * (n - 1), 1);
out = [sc0(1), sc1(1), sc1(2), sc1(3), height(res.history)-1, sum(res.history.LabelChanges), ...
    sec, intraS, max(abs(diag(res.S))), effDegRatio, nnzRatio];
end

function key = cfg_key(c)
key = sprintf('%d|%.6g|%.6g|%.6g|%.6g|%.6g|%.6g|%d|%s', ...
    c.k, c.nu, c.gamma, c.lambda, c.alpha, c.beta, c.xi, c.M0, mat2str(c.r));
end

function save_atomic(cFile, out)
tmpFile = [cFile '.tmp_' char(java.util.UUID.randomUUID()) '.mat'];
save(tmpFile, 'out');
movefile(tmpFile, cFile, 'f');
end

function info = get_ds_info(name)
switch name
    case 'Yale',            info = struct('file','Yale.mat');
    case 'ORL',             info = struct('file','ORL.mat');
    case 'GT',              info = struct('file','GT.mat');
    case 'Faces94',         info = struct('file','Faces94.mat');
    case 'COIL20',          info = struct('file','COIL20.mat');
    case 'COIL100_first20', info = struct('file','COIL100_first20.mat');
    otherwise, error('Unknown dataset: %s', name);
end
end
