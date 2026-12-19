function reproduce_v12(dataset, mode, workers, dataDir)
% Regenerate local experiments separately from the archived measurements.
arguments
    dataset (1,1) string = "all"
    mode (1,1) string {mustBeMember(mode,["locked","search"])} = "locked"
    workers (1,1) double {mustBeInteger,mustBePositive} = 1
    dataDir (1,1) string = ""
end
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(here,'core'));
if strlength(dataDir)==0, dataDir=fullfile(root,'data'); end
out = fullfile(root,'results');
if ~isfolder(out), mkdir(out); end
config = fullfile(root,'configs');
manifest = jsondecode(fileread(fullfile(config,'datasets.json')));
if dataset=="all", names=string(fieldnames(manifest))'; else, names=dataset; end
external = fullfile(root,'third_party','R-CDC-and-N-DSC','funs');
for file = ["work.m","work_Ratio.m","constructW_PKN.m"]
    assert(isfile(fullfile(external,file)), 'Missing spectral dependency. See README.');
end
assert(~isempty(which('tsne')) && ~isempty(which('randsample')), ...
    'Statistics and Machine Learning Toolbox is required.');
if workers>1
    assert(license('test','Distrib_Computing_Toolbox'),'Parallel Computing Toolbox required for workers > 1.');
end
previous = maxNumCompThreads(2);
finish = onCleanup(@() maxNumCompThreads(previous));
opts = struct('dataDir',char(dataDir),'workers',workers,'search',mode=="search");
for name = names
    assert(isfield(manifest,name),'Unknown dataset: %s',name);
    meta = manifest.(name);
    source = fullfile(dataDir,meta.File);
    inputSHA = file_sha256(source);
    d = load(source,'fea','gnd');
    assert(isequal(size(d.fea),meta.Shape(:)') && numel(d.gnd)==meta.Shape(end) ...
        && numel(unique(d.gnd))==meta.Classes && all(isfinite(d.gnd(:))) ...
        && all(isfinite(d.fea(:))) && min(d.fea(:))>=0 && max(d.fea(:))<=1, ...
        'Invalid data: %s',source);
    clear d
    if ~strcmpi(inputSHA,meta.SHA256)
        warning('Different MAT checksum for %s. Verify pixels, labels and ordering.',name);
    end
    stamp = fullfile(out,name+"_protocol.json");
    identity = struct('mode',mode,'input',inputSHA,...
        'tmantr',file_sha256(fullfile(config,'tmantr.json')),...
        'baselines',file_sha256(fullfile(config,'baselines.json')));
    if isfile(stamp)
        assert(strcmp(fileread(stamp),jsonencode(identity)), ...
            'Inputs, mode or configurations changed. Start in a clean checkout.');
    else
        assert(~isfolder(fullfile(out,'routeA_10seed',name)) && ...
            ~isfolder(fullfile(out,'baselines_10seed',name)), ...
            'Existing untracked run. Start in a clean checkout.');
        fid = fopen(stamp,'w');
        fprintf(fid,'%s',jsonencode(identity));
        fclose(fid);
    end
    ds = char(name);
    if opts.search, run_complete_search(ds,opts); end
    run_routeA_followup(ds,opts);
    run_baselines_10seed(ds,{},opts);
    if ~opts.search
        sensitivity = opts;
        sensitivity.sensitivityOnly = true;
        run_complete_search(ds,sensitivity);
    end
    projection = opts;
    projection.outDir = fullfile(out,'figures_routeA_10seed');
    projection.routeADir = fullfile(out,'routeA_10seed');
    project_embeddings({ds},projection);
end
end
