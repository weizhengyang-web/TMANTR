function best = run_complete_search(datasetName, opts)
% Complete 9-parameter block-coordinate grid search for direct-discrete TMANTR (Route A).
% Protocol (Plan 1 - 10 seeds, Pass 2 verification, fixed M0=20 budget):
%   Stage 1: Full 2D Grid over (k, nu)        [24 or 36 configs]
%   Stage 2: Full 2D Grid over (gamma, lambda)[40 or 56 configs]
%   Stage 3: Full 2D Grid over (alpha, beta)  [5 x 5 = 25 configs]
%   Stage 4: Full 1D Sweep over xi            [5 configs]
%   Stage 5: Full Rank Sweep over R           [10 configs: {2,3,4,5,8} x 2 orientations]
%   Stage 6: Pass-2 Full Coordinate Check     [re-sweep k, nu, gamma, lambda, alpha, beta]
%   Stage 7: Final 10-Seed (1:10, maxIter=100) Verification of Top-8 Unique Candidates
%   Stage 8: Dedicated M0 Sensitivity Sweep   [5, 10, 20, 30, 50] on 10 seeds (not used to cherry-pick)
%
% Supports parpool parallelism and per-stage CSV checkpointing/resumption.
if nargin < 2 || isempty(opts), opts = struct(); end
opts = fill_search_opts(datasetName, opts);

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'core'));

dataDir = opts.dataDir;
outDir = fullfile(opts.outDir, char(datasetName));
if ~isfolder(outDir), mkdir(outDir); end

dsInfo = get_dataset_spec(char(datasetName));
d = load(fullfile(dataDir, dsInfo.file), 'fea', 'gnd');
X = double(d.fea);
truth = d.gnd(:);
c = numel(unique(truth));
assert(c == dsInfo.classes, 'Class count mismatch for %s', datasetName);

% Start parallel pool if requested
if opts.workers > 1
    pool = gcp('nocreate');
    if isempty(pool)
        pool = parpool('Processes', opts.workers);
    elseif pool.NumWorkers ~= opts.workers
        error('Choose a worker count matching the active pool or close that pool first.');
    end
    pctRunOnAll('maxNumCompThreads(2);');
    pctRunOnAll(['addpath(''' strrep(fullfile(here, 'core'), '''', '''''') ''');']);
else
    maxNumCompThreads(opts.threads);
end

fprintf('\n==============================================================\n');
fprintf('Complete 9-Param Search (Plan 1, 10-Seed): %s (shape=%s, c=%d)\n', datasetName, mat2str(size(X)), c);
fprintf('Workers=%d | ScreenSeeds=%s (maxIter=%d) | FinalSeeds=%s (maxIter=%d) | maxEffDegRatio=%.2f\n', ...
    opts.workers, mat2str(opts.screenSeeds), opts.screenMaxIter, mat2str(opts.finalSeeds), opts.finalMaxIter, opts.maxEffDegRatio);
fprintf('==============================================================\n');

% Unified non-degenerate candidate sets (nu<=1, gamma<=1 prevent uniform-graph collapse under C0)
kGrid      = [3, 5, 10, 15, 20, 30];
nuGrid     = [0.001, 0.01, 0.1, 1];
gammaGrid  = [1e-4, 1e-3, 1e-2, 1e-1, 1];
lambdaGrid = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000];
alphaGrid  = [0.001, 0.01, 0.03, 0.1, 0.3];
betaGrid   = [0.1, 0.5, 2, 5, 10];
xiGrid     = [0.001, 0.003, 0.01, 0.03, 0.1];
M0Grid     = [5, 10, 20, 30, 50];
if ismember(char(datasetName), {'Faces94','COIL20','COIL100_first20'})
    nuGrid = [nuGrid, 5, 10];
    gammaGrid = [gammaGrid, 10, 100];
end
rankGrid   = build_rank_grid(dsInfo);

% Fixed global default budget M0 = 20 during main tuning
cur = struct('k', 5, 'nu', 0.01, 'gamma', 1e-3, 'lambda', 0.1, ...
    'alpha', 0.03, 'beta', 0.5, 'xi', 0.01, 'M0', 20, 'r', dsInfo.baseRank);

allCandidates = table();

if isfield(opts,'sensitivityOnly') && opts.sensitivityOnly
    best = jsondecode(fileread(fullfile(outDir,'best_config.json')));
    finalCfg = best.config;
    finalCfg.r = finalCfg.r(:)';
else
% --- Stage 1: Full 2D Grid over (k, nu)  ---
cfgs1 = {};
for ki = 1:numel(kGrid)
    for ni = 1:numel(nuGrid)
        cfg = cur; cfg.k = kGrid(ki); cfg.nu = nuGrid(ni);
        cfgs1{end+1} = cfg; %#ok<AGROW>
    end
end
t1 = run_stage(outDir, 'stage1_k_nu', X, truth, c, cfgs1, opts.screenSeeds, opts.screenMaxIter, opts);
[cur, bestRow1] = pick_winner(t1, cur, opts.maxEffDegRatio);
allCandidates = [allCandidates; t1];
fprintf('[Stage 1 k,nu] Winner: k=%d, nu=%.4g -> ACC=%.2f+-%.2f NMI=%.2f ARI=%.2f (intraS=%.3f effDeg=%.3f)\n', ...
    cur.k, cur.nu, bestRow1.ACC_mean, bestRow1.ACC_std, bestRow1.NMI_mean, bestRow1.ARI_mean, bestRow1.IntraS_mean, bestRow1.EffDegRatio_mean);

% --- Stage 2: Full 2D Grid over (gamma, lambda)  ---
cfgs2 = {};
for gi = 1:numel(gammaGrid)
    for li = 1:numel(lambdaGrid)
        cfg = cur; cfg.gamma = gammaGrid(gi); cfg.lambda = lambdaGrid(li);
        cfgs2{end+1} = cfg; %#ok<AGROW>
    end
end
t2 = run_stage(outDir, 'stage2_gamma_lambda', X, truth, c, cfgs2, opts.screenSeeds, opts.screenMaxIter, opts);
[cur, bestRow2] = pick_winner(t2, cur, opts.maxEffDegRatio);
allCandidates = [allCandidates; t2];
fprintf('[Stage 2 gamma,lambda] Winner: gamma=%.4g, lambda=%.4g -> ACC=%.2f+-%.2f NMI=%.2f ARI=%.2f (intraS=%.3f effDeg=%.3f)\n', ...
    cur.gamma, cur.lambda, bestRow2.ACC_mean, bestRow2.ACC_std, bestRow2.NMI_mean, bestRow2.ARI_mean, bestRow2.IntraS_mean, bestRow2.EffDegRatio_mean);

% --- Stage 3: Full 2D Grid over (alpha, beta) [25 configs] ---
cfgs3 = {};
for ai = 1:numel(alphaGrid)
    for bi = 1:numel(betaGrid)
        cfg = cur; cfg.alpha = alphaGrid(ai); cfg.beta = betaGrid(bi);
        cfgs3{end+1} = cfg; %#ok<AGROW>
    end
end
t3 = run_stage(outDir, 'stage3_alpha_beta', X, truth, c, cfgs3, opts.screenSeeds, opts.screenMaxIter, opts);
[cur, bestRow3] = pick_winner(t3, cur, opts.maxEffDegRatio);
allCandidates = [allCandidates; t3];
fprintf('[Stage 3 alpha,beta] Winner: alpha=%.4g, beta=%.4g -> ACC=%.2f+-%.2f NMI=%.2f ARI=%.2f (intraS=%.3f effDeg=%.3f)\n', ...
    cur.alpha, cur.beta, bestRow3.ACC_mean, bestRow3.ACC_std, bestRow3.NMI_mean, bestRow3.ARI_mean, bestRow3.IntraS_mean, bestRow3.EffDegRatio_mean);

% --- Stage 4: Full 1D Sweep over xi [5 configs] ---
cfgs4 = {};
for xi_i = 1:numel(xiGrid)
    cfg = cur; cfg.xi = xiGrid(xi_i);
    cfgs4{end+1} = cfg; %#ok<AGROW>
end
t4 = run_stage(outDir, 'stage4_xi', X, truth, c, cfgs4, opts.screenSeeds, opts.screenMaxIter, opts);
[cur, bestRow4] = pick_winner(t4, cur, opts.maxEffDegRatio);
allCandidates = [allCandidates; t4];
fprintf('[Stage 4 xi] Winner: xi=%.4g -> ACC=%.2f+-%.2f NMI=%.2f ARI=%.2f (effDeg=%.3f)\n', ...
    cur.xi, bestRow4.ACC_mean, bestRow4.ACC_std, bestRow4.NMI_mean, bestRow4.ARI_mean, bestRow4.EffDegRatio_mean);

% --- Stage 5: Full Rank Sweep over R [10 configs] ---
cfgs5 = {};
for ri = 1:numel(rankGrid)
    cfg = cur; cfg.r = rankGrid{ri};
    cfgs5{end+1} = cfg; %#ok<AGROW>
end
t5 = run_stage(outDir, 'stage5_rank', X, truth, c, cfgs5, opts.screenSeeds, opts.screenMaxIter, opts);
[cur, bestRow5] = pick_winner(t5, cur, opts.maxEffDegRatio);
allCandidates = [allCandidates; t5];
fprintf('[Stage 5 R] Winner: R=%s -> ACC=%.2f+-%.2f NMI=%.2f ARI=%.2f (effDeg=%.3f)\n', ...
    mat2str(cur.r), bestRow5.ACC_mean, bestRow5.ACC_std, bestRow5.NMI_mean, bestRow5.ARI_mean, bestRow5.EffDegRatio_mean);

% --- Stage 6: Pass-2 Coordinate Verification (re-sweep k, nu, gamma, lambda, alpha, beta) ---
cfgs6 = build_pass2_coord_cfgs(cur, kGrid, nuGrid, gammaGrid, lambdaGrid, alphaGrid, betaGrid);
t6 = run_stage(outDir, 'stage6_pass2_coord', X, truth, c, cfgs6, opts.screenSeeds, opts.screenMaxIter, opts);
[cur, bestRow6] = pick_winner(t6, cur, opts.maxEffDegRatio);
allCandidates = [allCandidates; t6];
fprintf('[Stage 6 Pass-2] Winner: k=%d nu=%.4g g=%.4g l=%.4g a=%.4g b=%.4g -> ACC=%.2f+-%.2f NMI=%.2f ARI=%.2f (effDeg=%.3f)\n', ...
    cur.k, cur.nu, cur.gamma, cur.lambda, cur.alpha, cur.beta, ...
    bestRow6.ACC_mean, bestRow6.ACC_std, bestRow6.NMI_mean, bestRow6.ARI_mean, bestRow6.EffDegRatio_mean);

% --- Stage 7: Final 10-Seed Full-Budget (maxIter=100) Verification of Top-8 Unique Candidates ---
topCfgs = select_top_unique(allCandidates, cur, opts.topK, opts.maxEffDegRatio);
t7 = run_stage(outDir, 'stage7_final_10seed', X, truth, c, topCfgs, opts.finalSeeds, opts.finalMaxIter, opts);
[finalCfg, finalRow] = pick_winner(t7, cur, opts.maxEffDegRatio);
fprintf('\n>>> FINAL WINNER (%s, %d seeds, maxIter=%d):\n', datasetName, numel(opts.finalSeeds), opts.finalMaxIter);
fprintf('    k=%d nu=%.4g gamma=%.4g lambda=%.4g alpha=%.4g beta=%.4g xi=%.4g M0=%d R=%s\n', ...
    finalCfg.k, finalCfg.nu, finalCfg.gamma, finalCfg.lambda, finalCfg.alpha, finalCfg.beta, finalCfg.xi, finalCfg.M0, mat2str(finalCfg.r));
fprintf('    ACC = %.2f +- %.2f | NMI = %.2f +- %.2f | ARI = %.2f +- %.2f | Time = %.2fs | intraA=%.3f intraS=%.3f effDeg=%.3f nnz=%.3f\n', ...
    finalRow.ACC_mean, finalRow.ACC_std, finalRow.NMI_mean, finalRow.NMI_std, ...
    finalRow.ARI_mean, finalRow.ARI_std, finalRow.Sec_mean, finalRow.IntraA_mean, finalRow.IntraS_mean, ...
    finalRow.EffDegRatio_mean, finalRow.NnzRatio_mean);

end
% --- Stage 8: Dedicated M0 Sensitivity (10 seeds, logged separately, not used for selection) ---
cfgs8 = {};
for mi = 1:numel(M0Grid)
    cfg = finalCfg; cfg.M0 = M0Grid(mi);
    cfgs8{end+1} = cfg; %#ok<AGROW>
end
t8 = run_stage(outDir, 'stage8_M0_sensitivity_10seed', X, truth, c, cfgs8, opts.finalSeeds, opts.finalMaxIter, opts);
fprintf('[Stage 8 M0 Sensitivity (10 seeds)] Done (%d M0 settings)\n', height(t8));

if isfield(opts,'sensitivityOnly') && opts.sensitivityOnly, return; end
% Save best_config.json and full 10-seed winner artifacts
best = struct('dataset', char(datasetName), 'config', finalCfg, ...
    'numSeeds', numel(opts.finalSeeds), ...
    'ACC_mean', finalRow.ACC_mean, 'ACC_std', finalRow.ACC_std, ...
    'NMI_mean', finalRow.NMI_mean, 'NMI_std', finalRow.NMI_std, ...
    'ARI_mean', finalRow.ARI_mean, 'ARI_std', finalRow.ARI_std, ...
    'Sec_mean', finalRow.Sec_mean, 'IntraA_mean', finalRow.IntraA_mean, 'IntraS_mean', finalRow.IntraS_mean, ...
    'EffDegRatio_mean', finalRow.EffDegRatio_mean, 'NnzRatio_mean', finalRow.NnzRatio_mean, ...
    'maxEffDegRatio', opts.maxEffDegRatio, ...
    'initGraph', opts.initGraph, 'initY', opts.initY, 'maxIter', opts.finalMaxIter);
fid = fopen(fullfile(outDir, 'best_config.json'), 'w');
fprintf(fid, '%s\n', jsonencode(best, 'PrettyPrint', true));
fclose(fid);

save_winner_artifacts(outDir, X, truth, c, finalCfg, opts.finalSeeds, opts.finalMaxIter, opts);
end

function cfgs = build_pass2_coord_cfgs(cur, kGrid, nuGrid, gammaGrid, lambdaGrid, alphaGrid, betaGrid)
cfgs = {cur};
seen = {cfg_key(cur)};
    function add_cand(cand)
        key = cfg_key(cand);
        if ~any(strcmp(seen, key))
            cfgs{end+1} = cand;
            seen{end+1} = key;
        end
    end
for v = kGrid,      c = cur; c.k = v;      add_cand(c); end
for v = nuGrid,     c = cur; c.nu = v;     add_cand(c); end
for v = gammaGrid,  c = cur; c.gamma = v;  add_cand(c); end
for v = lambdaGrid, c = cur; c.lambda = v; add_cand(c); end
for v = alphaGrid,  c = cur; c.alpha = v;  add_cand(c); end
for v = betaGrid,   c = cur; c.beta = v;   add_cand(c); end
end

function tbl = run_stage(outDir, stageName, X, truth, c, cfgs, seeds, maxIter, opts)
sumFile = fullfile(outDir, [stageName '_summary.csv']);
rawFile = fullfile(outDir, [stageName '_runs.csv']);
if isfile(sumFile) && isfile(rawFile) && ~opts.forceRerun
    fprintf('  [Resume] Loaded existing %s\n', sumFile);
    tbl = readtable(sumFile, 'TextType', 'string');
    return;
end

nCfg = numel(cfgs);
nSeeds = numel(seeds);
nJobs = nCfg * nSeeds;
jobCfgIdx = zeros(nJobs, 1);
jobSeed = zeros(nJobs, 1);
pos = 0;
for i = 1:nCfg
    for s = 1:nSeeds
        pos = pos + 1;
        jobCfgIdx(pos) = i;
        jobSeed(pos) = seeds(s);
    end
end

initGraph = opts.initGraph;
initY = opts.initY;
initPropSteps = opts.initPropSteps;
sameClass = (truth == truth');

% Per-run atomic checkpoint cache so sudden power loss / reboot loses at most the active batch
cacheDir = fullfile(outDir, 'cache', stageName);
if ~isfolder(cacheDir), mkdir(cacheDir); end
forceRerun = opts.forceRerun;

resMat = zeros(nJobs, 15);
tStage = tic;
if opts.workers > 1
    parfor j = 1:nJobs
        cfg = cfgs{jobCfgIdx(j)};
        sd = jobSeed(j);
        cFile = fullfile(cacheDir, sprintf('job_c%03d_s%02d.mat', jobCfgIdx(j), sd));
        if isfile(cFile) && ~forceRerun
            tmp = load(cFile, 'out');
            if numel(tmp.out) == 15
                resMat(j, :) = tmp.out;
            else
                out = eval_single(X, truth, sameClass, c, cfg, sd, maxIter, initGraph, initY, initPropSteps);
                save_job_atomic(cFile, out);
                resMat(j, :) = out;
            end
        else
            out = eval_single(X, truth, sameClass, c, cfg, sd, maxIter, initGraph, initY, initPropSteps);
            save_job_atomic(cFile, out);
            resMat(j, :) = out;
        end
    end
else
    for j = 1:nJobs
        cfg = cfgs{jobCfgIdx(j)};
        sd = jobSeed(j);
        cFile = fullfile(cacheDir, sprintf('job_c%03d_s%02d.mat', jobCfgIdx(j), sd));
        if isfile(cFile) && ~forceRerun
            tmp = load(cFile, 'out');
            if numel(tmp.out) == 15
                resMat(j, :) = tmp.out;
            else
                out = eval_single(X, truth, sameClass, c, cfg, sd, maxIter, initGraph, initY, initPropSteps);
                save_job_atomic(cFile, out);
                resMat(j, :) = out;
            end
        else
            out = eval_single(X, truth, sameClass, c, cfg, sd, maxIter, initGraph, initY, initPropSteps);
            save_job_atomic(cFile, out);
            resMat(j, :) = out;
        end
    end
end
fprintf('  [%s] %d configs x %d seeds = %d runs completed in %.1fs\n', stageName, nCfg, nSeeds, nJobs, toc(tStage));

rawRows = cell(nJobs, 1);
for j = 1:nJobs
    cfg = cfgs{jobCfgIdx(j)};
    v = resMat(j, :);
    rawRows{j} = table(string(stageName), jobCfgIdx(j), jobSeed(j), ...
        cfg.k, cfg.nu, cfg.gamma, cfg.lambda, cfg.alpha, cfg.beta, cfg.xi, cfg.M0, string(mat2str(cfg.r)), ...
        v(1), v(2), v(3), v(4), v(5), v(6), v(7), v(8), v(9), v(10), v(11), v(12), v(13), v(14), v(15), ...
        'VariableNames', {'Stage','CfgIdx','Seed','k','nu','gamma','lambda','alpha','beta','xi','M0','R', ...
        'InitACC','ACC','NMI','ARI','Iterations','TotalLabelChanges','Seconds','ObjStart','ObjEnd','MaxConstraint','IntraA','IntraS','MaxDiagS','EffDegRatio','NnzRatio'});
end
rawTbl = vertcat(rawRows{:});
writetable(rawTbl, rawFile);

sumRows = cell(nCfg, 1);
for i = 1:nCfg
    cfg = cfgs{i};
    idx = (jobCfgIdx == i);
    sub = resMat(idx, :);
    sdFn = @(col) std_safe(sub(:, col));
    sumRows{i} = table(string(stageName), i, nSeeds, ...
        cfg.k, cfg.nu, cfg.gamma, cfg.lambda, cfg.alpha, cfg.beta, cfg.xi, cfg.M0, string(mat2str(cfg.r)), ...
        mean(sub(:,1)), mean(sub(:,2)), sdFn(2), mean(sub(:,3)), sdFn(3), mean(sub(:,4)), sdFn(4), ...
        mean(sub(:,5)), mean(sub(:,6)), mean(sub(:,7)), max(sub(:,10)), mean(sub(:,11)), mean(sub(:,12)), max(sub(:,13)), ...
        mean(sub(:,14)), mean(sub(:,15)), ...
        'VariableNames', {'Stage','CfgIdx','NumSeeds','k','nu','gamma','lambda','alpha','beta','xi','M0','R', ...
        'InitACC_mean','ACC_mean','ACC_std','NMI_mean','NMI_std','ARI_mean','ARI_std', ...
        'Iter_mean','Chg_mean','Sec_mean','MaxConstraint','IntraA_mean','IntraS_mean','MaxDiagS','EffDegRatio_mean','NnzRatio_mean'});
end
tbl = vertcat(sumRows{:});
writetable(tbl, sumFile);
end

function s = std_safe(v)
if numel(v) <= 1, s = 0; else, s = std(v, 0); end
end

function out = eval_single(X, truth, sameClass, c, cfg, seed, maxIter, initGraph, initY, initPropSteps)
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
intraA = sum(res.A(sameClass)) / sum(res.A(:));
intraS = sum(res.S(sameClass)) / sum(res.S(:));
n = size(res.S, 1);
effDegRatio = (1.0 / max(mean(sum(res.S.^2, 2)), 1e-12)) / max(n - 1, 1);
nnzRatio = nnz(res.S > 1e-6) / max(n * (n - 1), 1);
out = [sc0(1), sc1(1), sc1(2), sc1(3), height(res.history)-1, sum(res.history.LabelChanges), ...
    sec, res.history.Objective(1), res.history.Objective(end), max(res.history.Constraint), ...
    intraA, intraS, max(abs(diag(res.S))), effDegRatio, nnzRatio];
end

function [winnerCfg, bestRow] = pick_winner(tbl, baseCfg, maxEffDegRatio)
if nargin < 3 || isempty(maxEffDegRatio), maxEffDegRatio = 1.0; end
if ismember('EffDegRatio_mean', tbl.Properties.VariableNames)
    valid = tbl.EffDegRatio_mean <= maxEffDegRatio;
    if any(valid)
        subTbl = tbl(valid, :);
    else
        [~, idxMin] = min(tbl.EffDegRatio_mean);
        subTbl = tbl(idxMin, :);
    end
else
    subTbl = tbl;
end
[~, ord] = sortrows([subTbl.ACC_mean, subTbl.NMI_mean, subTbl.ARI_mean], [-1, -2, -3]);
bestRow = subTbl(ord(1), :);
winnerCfg = baseCfg;
winnerCfg.k      = bestRow.k;
winnerCfg.nu     = bestRow.nu;
winnerCfg.gamma  = bestRow.gamma;
winnerCfg.lambda = bestRow.lambda;
winnerCfg.alpha  = bestRow.alpha;
winnerCfg.beta   = bestRow.beta;
winnerCfg.xi     = bestRow.xi;
winnerCfg.M0     = bestRow.M0;
winnerCfg.r      = str2num(char(bestRow.R)); %#ok<ST2NM>
end

function cfgs = select_top_unique(tbl, curCfg, topK, maxEffDegRatio)
if nargin < 4 || isempty(maxEffDegRatio), maxEffDegRatio = 1.0; end
if ismember('EffDegRatio_mean', tbl.Properties.VariableNames)
    valid = tbl.EffDegRatio_mean <= maxEffDegRatio;
    if any(valid)
        subTbl = tbl(valid, :);
    else
        subTbl = tbl;
    end
else
    subTbl = tbl;
end
[~, ord] = sortrows([subTbl.ACC_mean, subTbl.NMI_mean, subTbl.ARI_mean], [-1, -2, -3]);
cfgs = {curCfg};
seen = {cfg_key(curCfg)};
for idx = 1:numel(ord)
    if numel(cfgs) >= topK, break; end
    row = subTbl(ord(idx), :);
    cand = struct('k', row.k, 'nu', row.nu, 'gamma', row.gamma, 'lambda', row.lambda, ...
        'alpha', row.alpha, 'beta', row.beta, 'xi', row.xi, 'M0', row.M0, 'r', str2num(char(row.R))); %#ok<ST2NM>
    key = cfg_key(cand);
    if ~any(strcmp(seen, key))
        cfgs{end+1} = cand; %#ok<AGROW>
        seen{end+1} = key; %#ok<AGROW>
    end
end
end

function key = cfg_key(c)
key = sprintf('%d|%.6g|%.6g|%.6g|%.6g|%.6g|%.6g|%d|%s', ...
    c.k, c.nu, c.gamma, c.lambda, c.alpha, c.beta, c.xi, c.M0, mat2str(c.r));
end

function save_job_atomic(cFile, out)
tmpFile = [cFile '.tmp_' char(java.util.UUID.randomUUID()) '.mat'];
save(tmpFile, 'out');
movefile(tmpFile, cFile, 'f');
end

function save_winner_artifacts(outDir, X, truth, c, cfg, seeds, maxIter, opts)
artDir = fullfile(outDir, 'winner_artifacts');
if ~isfolder(artDir), mkdir(artDir); end
p = struct('alpha', cfg.alpha, 'beta', cfg.beta, 'gamma', cfg.gamma, ...
    'nu', cfg.nu, 'lambda', cfg.lambda, 'xi', cfg.xi, 'rho', 1.0);
o = struct('maxIter', maxIter, 'tol', 1e-6, 'stableRounds', 5, 'mode', 'baseline', ...
    'initStarts', cfg.M0, 'initScans', 50, 'labelScans', 10, ...
    'initGraph', opts.initGraph, 'initY', opts.initY, 'initPropSteps', opts.initPropSteps, ...
    'projector', 'newton', 'verbose', false);
sameClass = (truth == truth');
forceRerun = opts.forceRerun;
nS = numel(seeds);
if opts.workers > 1
    parfor si = 1:nS
        s = seeds(si);
        save_single_artifact(artDir, X, truth, sameClass, c, cfg, p, o, s, forceRerun);
    end
else
    for si = 1:nS
        s = seeds(si);
        save_single_artifact(artDir, X, truth, sameClass, c, cfg, p, o, s, forceRerun);
    end
end
end

function save_single_artifact(artDir, X, truth, sameClass, c, cfg, p, o, s, forceRerun)
histFile = fullfile(artDir, sprintf('history_s%d.csv', s));
lblFile  = fullfile(artDir, sprintf('labels_s%d.csv', s));
matFile  = fullfile(artDir, 'model_s1.mat');
if isfile(histFile) && isfile(lblFile) && (s ~= 1 || isfile(matFile)) && ~forceRerun
    return;
end
rng(s, 'twister');
t0 = tic;
res = tm_direct_train(X, cfg.r, cfg.k, c, p, o);
sec = toc(t0);
sc = tm_metrics(truth, res.labels);
writetable(res.history, histFile);
lblTbl = table((1:numel(truth))', truth, res.initialLabels, res.labels, ...
    'VariableNames', {'Sample','Truth','InitialLabel','FinalLabel'});
writetable(lblTbl, lblFile);
if s == 1
    H = res.H; S = res.S; Z = res.Z; A = res.A;
    intraA = sum(A(sameClass)) / sum(A(:));
    intraS = sum(S(sameClass)) / sum(S(:));
    save(matFile, 'H', 'S', 'Z', 'A', 'truth', 'cfg', 'sc', 'sec', 'intraA', 'intraS', '-v7.3');
end
end

function opts = fill_search_opts(datasetName, opts)
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
if ~isfield(opts, 'dataDir'), opts.dataDir = fullfile(root, 'data'); end
if ~isfield(opts, 'outDir'), opts.outDir = fullfile(root, 'results', 'routeA_10seed'); end
if ~isfield(opts, 'workers'), opts.workers = 1; end
if ~isfield(opts, 'threads'), opts.threads = 2; end
if ~isfield(opts, 'finalSeeds'), opts.finalSeeds = 1:10; end
if ~isfield(opts, 'finalMaxIter'), opts.finalMaxIter = 100; end
if ~isfield(opts, 'topK'), opts.topK = 8; end
if ~isfield(opts, 'initGraph'), opts.initGraph = 'Z_prop'; end
if ~isfield(opts, 'initY'), opts.initY = 'mixed'; end
if ~isfield(opts, 'initPropSteps'), opts.initPropSteps = 50; end
if ~isfield(opts, 'forceRerun'), opts.forceRerun = false; end
if ~isfield(opts, 'maxEffDegRatio'), opts.maxEffDegRatio = Inf;
    if ismember(char(datasetName),{'Yale','ORL'}), opts.maxEffDegRatio = 0.25; end
end

if ~isfield(opts, 'screenSeeds')
    switch char(datasetName)
        case 'Yale', opts.screenSeeds = 1:5;
        case 'ORL',  opts.screenSeeds = 1:3;
        otherwise,   opts.screenSeeds = 1:2;
    end
end
if ~isfield(opts, 'screenMaxIter')
    switch char(datasetName)
        case {'Yale', 'ORL'}, opts.screenMaxIter = 60;
        otherwise,            opts.screenMaxIter = 40;
    end
end
end

function info = get_dataset_spec(name)
switch name
    case 'Yale'
        info = struct('file','Yale.mat','classes',15,'order',3,'endPair',[3, 5],'baseRank',[3, 3, 5]);
    case 'ORL'
        info = struct('file','ORL.mat','classes',40,'order',3,'endPair',[4, 10],'baseRank',[4, 3, 10]);
    case 'GT'
        info = struct('file','GT.mat','classes',50,'order',4,'endPair',[2, 25],'baseRank',[2, 3, 3, 25]);
    case 'Faces94'
        info = struct('file','Faces94.mat','classes',72,'order',4,'endPair',[3, 24],'baseRank',[3, 3, 3, 24]);
    case 'COIL20'
        info = struct('file','COIL20.mat','classes',20,'order',3,'endPair',[4, 5],'baseRank',[4, 3, 5]);
    case 'COIL100_first20'
        info = struct('file','COIL100_first20.mat','classes',20,'order',4,'endPair',[4, 5],'baseRank',[4, 3, 3, 5]);
    otherwise
        error('Unknown dataset: %s', name);
end
end

function grid = build_rank_grid(info)
inner = [2, 3, 4, 5, 8];
p1 = info.endPair(1);
p2 = info.endPair(2);
grid = {};
for r = inner
    if info.order == 3
        grid{end+1} = [p1, r, p2]; %#ok<AGROW>
        grid{end+1} = [p2, r, p1]; %#ok<AGROW>
    else
        grid{end+1} = [p1, r, r, p2]; %#ok<AGROW>
        grid{end+1} = [p2, r, r, p1]; %#ok<AGROW>
    end
end
end
