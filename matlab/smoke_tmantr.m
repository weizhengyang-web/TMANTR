function smoke_tmantr()
% Exercise three- and four-mode training without image data.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'core'));
cfg = jsondecode(fileread(fullfile(here, '..', 'configs', 'tmantr.json')));
o = cfg.Yale.o;
o.maxIter = 2;
o.coreSteps = 2;
o.zSteps = 2;
o.initStarts = 2;
o.initScans = 3;
p = cfg.Yale.p;
for shape = {[4 5 18], [4 5 3 18]}
    rng(99, 'twister');
    X = rand(shape{1});
    test = tm_direct_train(X, 2 * ones(1, ndims(X)), 3, 3, p, o);
    assert(height(test.history) == 3);
    assert(max(test.history.Constraint) < 1e-8);
    assert(all(diff(test.history.Objective) < 1e-7));
    assert(numel(unique(test.labels)) == 3);
end
assert(max(abs(tm_metrics([1;1;2;2], [3;3;1;1]) - 100)) < 1e-10);
disp('TMANTR smoke test passed.');
end
