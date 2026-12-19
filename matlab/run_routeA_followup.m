function run_routeA_followup(datasetName, opts)
% Runs 10-seed Ablations (A-G), 10-seed Global Default Control, and 10-seed Full Rank Sensitivity
% with per-run atomic checkpointing so sudden reboots never lose completed jobs.
if nargin < 2 || isempty(opts), opts = struct(); end
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(here, 'core'));
if ~isfield(opts, 'dataDir'), opts.dataDir = fullfile(root, 'data'); end
if ~isfield(opts, 'outDir'), opts.outDir = fullfile(root, 'results', 'routeA_10seed'); end
if ~isfield(opts, 'workers'), opts.workers = 1; end
if ~isfield(opts, 'seeds'), opts.seeds = 1:10; end
if ~isfield(opts, 'maxIter'), opts.maxIter = 100; end
if ~isfield(opts, 'forceRerun'), opts.forceRerun = false; end
if ~isfield(opts, 'tasks'), opts.tasks = {'ablation', 'default', 'rank'}; end

dsDir = fullfile(opts.outDir, char(datasetName));
bestFile = fullfile(dsDir, 'best_config.json');
if ~isfolder(dsDir), mkdir(dsDir); end
if isfield(opts,'search') && opts.search
    best = jsondecode(fileread(bestFile));
else
    presets = jsondecode(fileread(fullfile(root,'configs','tmantr.json')));
    cf = presets.(datasetName);
    params = cf.p; params.r = cf.r(:)'; params.M0 = cf.o.initStarts; params.k = cf.k;
    best = struct('dataset',datasetName,'config',params,'initGraph',cf.o.initGraph,'initY',cf.o.initY);
end
artDir = fullfile(dsDir,'winner_artifacts');
if ~isfolder(artDir), mkdir(artDir); end
limit = opts.workers;
if limit == 1, limit = 0; end
cfg = best.config;
cfg.r = cfg.r(:)';

dsInfo = get_ds_info(char(datasetName));
d = load(fullfile(opts.dataDir, dsInfo.file), 'fea', 'gnd');
X = double(d.fea);
truth = d.gnd(:);
c = numel(unique(truth));
sameClass = (truth == truth');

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

fprintf('\n=== Route A Follow-up (10 Seeds): %s ===\n', datasetName);
forceRerun = opts.forceRerun;

% 1. Ablations A-G (7 variants x 10 seeds = 70 runs)
if any(strcmpi(opts.tasks, 'ablation'))
    abRawFile = fullfile(dsDir, 'ablation_AG_10seed_runs.csv');
    abSumFile = fullfile(dsDir, 'ablation_AG_10seed_summary.csv');
    abPairFile = fullfile(dsDir, 'ablation_AG_10seed_paired.csv');
    if ~isfile(abSumFile) || forceRerun
        cacheDir = fullfile(dsDir, 'cache', 'ablation_AG_10seed');
        if ~isfolder(cacheDir), mkdir(cacheDir); end
        variants = {'A', 'B', 'C', 'D', 'E', 'F', 'G'};
        nV = numel(variants);
        nS = numel(opts.seeds);
        nJobs = nV * nS;
        jobV = zeros(nJobs, 1);
        jobS = zeros(nJobs, 1);
        pos = 0;
        for vi = 1:nV
            for si = 1:nS
                pos = pos + 1;
                jobV(pos) = vi;
                jobS(pos) = opts.seeds(si);
            end
        end
        resMat = zeros(nJobs, 9);
        initGraph = best.initGraph;
        initY = best.initY;
        maxIter = opts.maxIter;
        t0 = tic;
        parfor (j = 1:nJobs, limit)
            vName = variants{jobV(j)};
            sd = jobS(j);
            cFile = fullfile(cacheDir, sprintf('var_%s_s%02d.mat', vName, sd));
            if isfile(cFile) && ~forceRerun
                tmp = load(cFile, 'out');
                resMat(j, :) = tmp.out;
            else
                out = eval_ablation_one(X, truth, sameClass, c, cfg, vName, sd, maxIter, initGraph, initY, artDir);
                save_atomic(cFile, out);
                resMat(j, :) = out;
            end
        end
        fprintf('  [Ablation A-G] 70 runs completed in %.1fs\n', toc(t0));

        rawRows = cell(nJobs, 1);
        for j = 1:nJobs
            v = resMat(j, :);
            rawRows{j} = table(string(datasetName), string(variants{jobV(j)}), jobS(j), ...
                v(1), v(2), v(3), v(4), v(5), v(6), v(7), v(8), v(9), ...
                'VariableNames', {'Dataset','Variant','Seed','InitACC','ACC','NMI','ARI', ...
                'Iterations','TotalLabelChanges','Seconds','IntraS','MaxDiagS'});
        end
        writetable(vertcat(rawRows{:}), abRawFile);

        sumRows = cell(nV, 1);
        accA = resMat(jobV == 1, 2);
        pairRows = cell(nV - 1, 1);
        for vi = 1:nV
            sub = resMat(jobV == vi, :);
            sumRows{vi} = table(string(datasetName), string(variants{vi}), nS, ...
                mean(sub(:,2)), std(sub(:,2), 0), mean(sub(:,3)), std(sub(:,3), 0), ...
                mean(sub(:,4)), std(sub(:,4), 0), mean(sub(:,7)), mean(sub(:,8)), ...
                'VariableNames', {'Dataset','Variant','NumSeeds','ACC_mean','ACC_std', ...
                'NMI_mean','NMI_std','ARI_mean','ARI_std','Sec_mean','IntraS_mean'});
            fprintf('    Variant %s: ACC=%5.2f+-%4.2f | NMI=%5.2f+-%4.2f | ARI=%5.2f+-%4.2f | intraS=%.3f\n', ...
                variants{vi}, mean(sub(:,2)), std(sub(:,2),0), mean(sub(:,3)), std(sub(:,3),0), ...
                mean(sub(:,4)), std(sub(:,4),0), mean(sub(:,8)));
            if vi > 1
                diffA = accA - sub(:, 2);
                delta = round(accA*numel(truth)/100) - round(sub(:,2)*numel(truth)/100);
                d = delta(delta~=0);
                pVal = 1;
                if ~isempty(d)
                    % Twice the midrank, with zero differences removed.
                    ranks = 1 + sum(abs(d)>abs(d)',2) + sum(abs(d)>=abs(d)',2);
                    signs = 2*(dec2bin(0:(2^numel(d)-1),numel(d))-'0')-1;
                    pVal = mean(abs(signs*ranks) >= abs(sign(d)'*ranks));
                end
                pairRows{vi - 1} = table(string(datasetName), string(['A-' variants{vi}]), ...
                    mean(diffA), std(diffA, 0), pVal, ...
                    'VariableNames', {'Dataset','Comparison','DeltaACC_mean','DeltaACC_std','Wilcoxon_p'});
            end
        end
        if ~isfield(opts,'search') || ~opts.search
            fields = {'ACC_mean','ACC_std','NMI_mean','NMI_std','ARI_mean','ARI_std','Sec_mean','IntraS_mean'};
            for f = fields, best.(f{1}) = sumRows{1}.(f{1}); end
            best.numSeeds = nS;
            fid = fopen(bestFile,'w');
            fprintf(fid,'%s\n',jsonencode(best,'PrettyPrint',true));
            fclose(fid);
        end
        writetable(vertcat(sumRows{:}), abSumFile);
        writetable(vertcat(pairRows{:}), abPairFile);
    else
        fprintf('  [Resume] Ablation A-G already complete\n');
    end
end

% 2. Zero-Tuning Global Default Config Control (10 seeds, same params across all 6 datasets)
if any(strcmpi(opts.tasks, 'default'))
    defFile = fullfile(dsDir, 'default_global_10seed.csv');
    if ~isfile(defFile) || forceRerun
        cacheDir = fullfile(dsDir, 'cache', 'default_global_10seed');
        if ~isfolder(cacheDir), mkdir(cacheDir); end
        nS = numel(opts.seeds);
        resMat = zeros(nS, 5);
        baseR = dsInfo.baseRank; maxIter = opts.maxIter; seeds = opts.seeds;
        parfor (si = 1:nS, limit)
            sd = seeds(si);
            cFile = fullfile(cacheDir, sprintf('def_s%02d.mat', sd));
            if isfile(cFile) && ~forceRerun
                tmp = load(cFile, 'out');
                resMat(si, :) = tmp.out;
            else
                p = struct('alpha', 0.03, 'beta', 0.5, 'gamma', 1e-3, 'nu', 0.01, 'lambda', 0.1, 'xi', 0.01, 'rho', 1.0);
                o = struct('maxIter', maxIter, 'tol', 1e-6, 'stableRounds', 5, 'mode', 'baseline', ...
                    'initStarts', 20, 'initScans', 50, 'labelScans', 10, ...
                    'initGraph', 'Z_prop', 'initY', 'mixed', 'initPropSteps', 50, ...
                    'projector', 'newton', 'verbose', false);
                rng(sd, 'twister'); ts = tic;
                res = tm_direct_train(X, baseR, 5, c, p, o);
                sec = toc(ts);
                sc = tm_metrics(truth, res.labels);
                intraS = sum(res.S(sameClass)) / sum(res.S(:));
                out = [sc(1), sc(2), sc(3), sec, intraS];
                save_atomic(cFile, out);
                resMat(si, :) = out;
            end
        end
        defTbl = table(repmat(string(datasetName), nS, 1), opts.seeds(:), ...
            resMat(:,1), resMat(:,2), resMat(:,3), resMat(:,4), resMat(:,5), ...
            'VariableNames', {'Dataset','Seed','ACC','NMI','ARI','Seconds','IntraS'});
        writetable(defTbl, defFile);
        fprintf('  [Global Default] ACC=%5.2f+-%4.2f | NMI=%5.2f+-%4.2f | ARI=%5.2f+-%4.2f | intraS=%.3f\n', ...
            mean(resMat(:,1)), std(resMat(:,1),0), mean(resMat(:,2)), std(resMat(:,2),0), ...
            mean(resMat(:,3)), std(resMat(:,3),0), mean(resMat(:,5)));
    else
        fprintf('  [Resume] Global Default already complete\n');
    end
end

% 3. Full 10-Seed Rank Sensitivity at final winner config (10 rank configs x 10 seeds = 100 runs)
if any(strcmpi(opts.tasks, 'rank'))
    rkRawFile = fullfile(dsDir, 'rank_10seed_runs.csv');
    rkSumFile = fullfile(dsDir, 'rank_10seed_summary.csv');
    if ~isfile(rkSumFile) || forceRerun
        cacheDir = fullfile(dsDir, 'cache', 'rank_10seed');
        if ~isfolder(cacheDir), mkdir(cacheDir); end
        inner = [2, 3, 4, 5, 8];
        p1 = dsInfo.endPair(1); p2 = dsInfo.endPair(2);
        rGrid = {}; rOrient = {}; rInner = [];
        for rv = inner
            if dsInfo.order == 3
                rGrid{end+1} = [p1, rv, p2]; rOrient{end+1} = sprintf('%d->%d', p1, p2); rInner(end+1) = rv; %#ok<AGROW>
                rGrid{end+1} = [p2, rv, p1]; rOrient{end+1} = sprintf('%d->%d', p2, p1); rInner(end+1) = rv; %#ok<AGROW>
            else
                rGrid{end+1} = [p1, rv, rv, p2]; rOrient{end+1} = sprintf('%d->%d', p1, p2); rInner(end+1) = rv; %#ok<AGROW>
                rGrid{end+1} = [p2, rv, rv, p1]; rOrient{end+1} = sprintf('%d->%d', p2, p1); rInner(end+1) = rv; %#ok<AGROW>
            end
        end
        nR = numel(rGrid); nS = numel(opts.seeds); nJobs = nR * nS;
        jobR = zeros(nJobs, 1); jobS = zeros(nJobs, 1); pos = 0;
        for ri = 1:nR
            for si = 1:nS, pos = pos + 1; jobR(pos) = ri; jobS(pos) = opts.seeds(si); end
        end
        resMat = zeros(nJobs, 5);
        initGraph = best.initGraph; initY = best.initY; maxIter = opts.maxIter;
        t0 = tic;
        parfor (j = 1:nJobs, limit)
            ri = jobR(j); sd = jobS(j);
            cFile = fullfile(cacheDir, sprintf('rk_%02d_s%02d.mat', ri, sd));
            if isfile(cFile) && ~forceRerun
                tmp = load(cFile, 'out');
                resMat(j, :) = tmp.out;
            else
                rv = rGrid{ri};
                p = struct('alpha', cfg.alpha, 'beta', cfg.beta, 'gamma', cfg.gamma, ...
                    'nu', cfg.nu, 'lambda', cfg.lambda, 'xi', cfg.xi, 'rho', 1.0);
                o = struct('maxIter', maxIter, 'tol', 1e-6, 'stableRounds', 5, 'mode', 'baseline', ...
                    'initStarts', cfg.M0, 'initScans', 50, 'labelScans', 10, ...
                    'initGraph', initGraph, 'initY', initY, 'initPropSteps', 50, ...
                    'projector', 'newton', 'verbose', false);
                rng(sd, 'twister'); ts = tic;
                res = tm_direct_train(X, rv, cfg.k, c, p, o);
                sec = toc(ts);
                sc = tm_metrics(truth, res.labels);
                out = [sc(1), sc(2), sc(3), sec, height(res.history)-1];
                save_atomic(cFile, out);
                resMat(j, :) = out;
            end
        end
        fprintf('  [Rank 10-seed] 100 runs completed in %.1fs\n', toc(t0));
        rawRows = cell(nJobs, 1);
        for j = 1:nJobs
            ri = jobR(j); v = resMat(j, :);
            rawRows{j} = table(string(datasetName), string(rOrient{ri}), rInner(ri), string(mat2str(rGrid{ri})), ...
                jobS(j), v(1), v(2), v(3), v(4), v(5), ...
                'VariableNames', {'Dataset','Orientation','InternalRank','R','Seed','ACC','NMI','ARI','Seconds','Iterations'});
        end
        writetable(vertcat(rawRows{:}), rkRawFile);
        sumRows = cell(nR, 1);
        for ri = 1:nR
            sub = resMat(jobR == ri, :);
            sumRows{ri} = table(string(datasetName), string(rOrient{ri}), rInner(ri), string(mat2str(rGrid{ri})), nS, ...
                mean(sub(:,1)), std(sub(:,1),0), mean(sub(:,2)), std(sub(:,2),0), mean(sub(:,3)), std(sub(:,3),0), mean(sub(:,4)), ...
                'VariableNames', {'Dataset','Orientation','InternalRank','R','NumSeeds','ACC_mean','ACC_std','NMI_mean','NMI_std','ARI_mean','ARI_std','Sec_mean'});
        end
        writetable(vertcat(sumRows{:}), rkSumFile);
    else
        fprintf('  [Resume] Rank 10-seed already complete\n');
    end
end
end

function out = eval_ablation_one(X, truth, sameClass, c, cfg, vName, sd, maxIter, initGraph, initY, artDir)
p = struct('alpha', cfg.alpha, 'beta', cfg.beta, 'gamma', cfg.gamma, ...
    'nu', cfg.nu, 'lambda', cfg.lambda, 'xi', cfg.xi, 'rho', 1.0);
o = struct('maxIter', maxIter, 'tol', 1e-6, 'stableRounds', 5, 'mode', 'baseline', ...
    'initStarts', cfg.M0, 'initScans', 50, 'labelScans', 10, ...
    'initGraph', initGraph, 'initY', initY, 'initPropSteps', 50, ...
    'projector', 'newton', 'inertiaS', false, 'cutFeedback', true, 'verbose', false);
switch vName
    case 'B', p.rho = 0;
    case 'C', p.beta = 0;
    case 'D', p.alpha = 0;
    case 'E', p.alpha = 0; p.beta = 0;
    case 'F', o.inertiaS = true;
    case 'G', o.cutFeedback = false;
end
rng(sd, 'twister');
ts = tic;
res = tm_direct_train(X, cfg.r, cfg.k, c, p, o);
sec = toc(ts);
if strcmp(vName,'A')
    writetable(res.history, fullfile(artDir,sprintf('history_s%d.csv',sd)));
    labels = table((1:numel(truth))',truth,res.initialLabels,res.labels, ...
        'VariableNames',{'Sample','Truth','InitialLabel','FinalLabel'});
    writetable(labels,fullfile(artDir,sprintf('labels_s%d.csv',sd)));
    if sd == 1
        H = res.H; S = res.S; Z = res.Z; A = res.A;
        intraA = sum(A(sameClass))/sum(A(:)); intraS = sum(S(sameClass))/sum(S(:));
        sc = tm_metrics(truth,res.labels);
        save(fullfile(artDir,'model_s1.mat'),'H','S','Z','A','truth','cfg','sc','sec','intraA','intraS','-v7.3');
    end
end
sc0 = tm_metrics(truth, res.initialLabels);
sc1 = tm_metrics(truth, res.labels);
intraS = sum(res.S(sameClass)) / sum(res.S(:));
out = [sc0(1), sc1(1), sc1(2), sc1(3), height(res.history)-1, ...
    sum(res.history.LabelChanges), sec, intraS, max(abs(diag(res.S)))];
end

function save_atomic(cFile, out)
tmpFile = [cFile '.tmp_' char(java.util.UUID.randomUUID()) '.mat'];
save(tmpFile, 'out');
movefile(tmpFile, cFile, 'f');
end

function info = get_ds_info(name)
switch name
    case 'Yale',            info = struct('file','Yale.mat','order',3,'endPair',[3, 5],'baseRank',[3, 3, 5]);
    case 'ORL',             info = struct('file','ORL.mat','order',3,'endPair',[4, 10],'baseRank',[4, 3, 10]);
    case 'GT',              info = struct('file','GT.mat','order',4,'endPair',[2, 25],'baseRank',[2, 3, 3, 25]);
    case 'Faces94',         info = struct('file','Faces94.mat','order',4,'endPair',[3, 24],'baseRank',[3, 3, 3, 24]);
    case 'COIL20',          info = struct('file','COIL20.mat','order',3,'endPair',[4, 5],'baseRank',[4, 3, 5]);
    case 'COIL100_first20', info = struct('file','COIL100_first20.mat','order',4,'endPair',[4, 5],'baseRank',[4, 3, 3, 5]);
    otherwise, error('Unknown dataset: %s', name);
end
end
