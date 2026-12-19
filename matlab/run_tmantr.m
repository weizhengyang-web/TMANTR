function metrics = run_tmantr(dataset, dataDir, outputDir, seeds, strictHash)
% Run TMANTR on one or all configured image datasets.
arguments
    dataset (1,1) string
    dataDir (1,1) string = ""
    outputDir (1,1) string = ""
    seeds (1,:) double {mustBeInteger,mustBePositive} = 1:10
    strictHash (1,1) logical = false
end
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(here, 'core'));
if strlength(dataDir) == 0, dataDir = fullfile(root, 'data'); end
if strlength(outputDir) == 0, outputDir = fullfile(root, 'results', 'main'); end
assert(~isempty(seeds) && numel(unique(seeds)) == numel(seeds));
configs = jsondecode(fileread(fullfile(root, 'configs', 'tmantr.json')));
manifest = jsondecode(fileread(fullfile(root, 'configs', 'datasets.json')));
if dataset == "all", sets = string(fieldnames(configs))'; else, sets = dataset; end
previousThreads = maxNumCompThreads(2);
restoreThreads = onCleanup(@() maxNumCompThreads(previousThreads));
if ~isfolder(outputDir), mkdir(outputDir); end
metrics = table();
for name = sets
    assert(isfield(configs, name), 'Unknown dataset: %s', name);
    cf = configs.(name);
    info = manifest.(name);
    source = fullfile(dataDir, info.File);
    inputHash = file_sha256(source);
    if strictHash
        assert(strcmp(inputHash, info.SHA256), 'Input checksum differs: %s', source);
    end
    d = load(source, 'fea', 'gnd');
    X = double(d.fea);
    truth = d.gnd(:);
    count = numel(unique(truth));
    assert(isequal(size(X), info.Shape(:)') && numel(truth) == size(X, ndims(X)));
    assert(count == info.Classes && all(isfinite(X(:))) && min(X(:)) >= 0 && max(X(:)) <= 1);
    for seed = seeds
        trial = fullfile(outputDir, sprintf('%s_main_s%d', name, seed));
        if ~isfolder(trial), mkdir(trial); end
        final = fullfile(trial, 'result.mat');
        identity = struct('dataset', name, 'inputSHA256', inputHash, 'seed', seed, 'config', cf);
        if isfile(final)
            saved = load(final, 'row', 'identity');
            assert(isequaln(saved.identity, identity), 'Saved result belongs to another configuration.');
            row = saved.row;
        else
            rng(seed, 'twister');
            timer = tic;
            result = tm_direct_train(X, cf.r(:)', cf.k, count, cf.p, cf.o);
            seconds = toc(timer);
            scores = tm_metrics(truth, result.labels);
            row = table(name, seed, scores(1), scores(2), scores(3), seconds, ...
                height(result.history)-1, string(result.stop), ...
                'VariableNames', {'Dataset','Seed','ACC','NMI','ARI','TrainSeconds','Iterations','Stop'});
            labels = table((1:numel(truth))', truth, result.initialLabels, result.labels, ...
                'VariableNames', {'Sample','Truth','InitialLabel','FinalLabel'});
            writetable(labels, fullfile(trial, 'labels.csv'));
            writetable(result.history, fullfile(trial, 'history.csv'));
            writetable(result.search, fullfile(trial, 'search.csv'));
            restored = readtable(fullfile(trial, 'labels.csv'));
            assert(isequal(restored.FinalLabel, result.labels));
            assert(max(abs(tm_metrics(restored.Truth, restored.FinalLabel) - scores)) < 1e-9);
            assert(max(result.history.Constraint) < 1e-8 && all(diff(result.history.Objective) < 1e-7));
            pending = fullfile(trial, 'pending.mat');
            save(pending, 'identity', 'row', 'result', '-v7.3');
            movefile(pending, final, 'f');
        end
        metrics = [metrics; row]; %#ok<AGROW>
        disp(row);
    end
end
end
