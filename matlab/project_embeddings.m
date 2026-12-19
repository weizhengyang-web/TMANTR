function project_embeddings(datasets,opts)
% Reproduce both rows of Fig. 12, keeping MATLAB coordinates for the Python plots.
if ~isfolder(opts.outDir), mkdir(opts.outDir); end
cacheFile = fullfile(opts.outDir, 'tsne_coords_routeA_cache.mat');
if isfile(cacheFile)
    S = load(cacheFile, 'coords');
    coords = S.coords;
else
    coords = struct();
end

for di = 1:numel(datasets)
    ds = datasets{di};
    if ~isfield(coords, ds)
        fprintf('  Computing t-SNE for %s...\n', ds);
        dm = load(fullfile(opts.dataDir, [ds '.mat']), 'fea', 'gnd');
        X = double(dm.fea);
        y = dm.gnd(:);
        n = numel(y);
        Xraw = reshape(X, [], n)'; % n x D
        mm = load(fullfile(opts.routeADir, ds, 'winner_artifacts', 'model_s1.mat'), 'H', 'truth');
        H = double(mm.H);

        perp = min(30, max(5, floor((n - 1) / 5)));
        rng(42, 'twister');
        Zraw = tsne(Xraw, 'NumDimensions', 2, 'Perplexity', perp, ...
            'NumPCAComponents', min([50, size(Xraw, 2), n - 1]), 'Standardize', false);
        rng(42, 'twister');
        ZH = tsne(H, 'NumDimensions', 2, 'Perplexity', perp, ...
            'NumPCAComponents', min([50, size(H, 2), n - 1]), 'Standardize', false);

        coords.(ds) = struct('Zraw', Zraw, 'ZH', ZH, 'y', y);
        save(cacheFile, 'coords','-v7');
    end
end

end
