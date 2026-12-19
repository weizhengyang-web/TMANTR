function prepare(dataset, source, outputFile)
%PREPARE Convert a feature matrix or image folders to TMANTR input.
%   prepare('ORL', 'path/to/att_faces', 'data/ORL.mat')
arguments
    dataset (1,1) string {mustBeMember(dataset,["Yale","COIL20","ORL","GT","Faces94"])}
    source (1,1) string
    outputFile (1,1) string
end
assert(~isfile(outputFile),'Output already exists. Choose a new path.');
root = fileparts(fileparts(mfilename('fullpath')));
manifest = jsondecode(fileread(fullfile(root,'configs','datasets.json')));
info = manifest.(dataset);
shape = info.Shape(:)';
n = shape(end);
perClass = n / info.Classes;

if dataset == "Yale" || dataset == "COIL20"
    d = load(source,'fea','gnd');
    assert(isequal(size(d.fea),[n 1024]),'Expected %d rows of 1024 features.',n);
    fea = reshape(double(d.fea).',shape);
    if dataset == "Yale", fea = fea / 255; end
    gnd = d.gnd(:);
else
    [paths,gnd] = collectImages(dataset,source,info.Classes,perClass);
    fea = zeros(shape);
    for i = 1:n
        [img,map] = imread(paths(i));
        if ~isempty(map)
            img = uint8(255 * ind2rgb(img,map));
        end
        if dataset == "ORL"
            if size(img,3) == 3, img = rgb2gray(img); end
            fea(:,:,i) = resizeImage(img,shape(1:2));
        else
            if ismatrix(img), img = repmat(img,1,1,3); end
            fea(:,:,:,i) = resizeImage(img,shape(1:2));
        end
    end
end

assert(isnumeric(gnd) && isreal(gnd) && numel(gnd)==n && all(isfinite(gnd)), ...
    'Invalid label vector.');
[classes,~,idx] = unique(gnd);
assert(numel(classes)==info.Classes && all(accumarray(idx,1)==perClass), ...
    'Expected %d classes with %d samples per class.',info.Classes,perClass);
assert(isreal(fea) && all(isfinite(fea(:))) && min(fea(:))>=0 && max(fea(:))<=1, ...
    'Expected finite pixels in [0,1].');
parent = fileparts(outputFile);
if strlength(parent)>0 && ~isfolder(parent), mkdir(parent); end
save(outputFile,'fea','gnd','-v7');
end

function [paths,labels] = collectImages(dataset,source,count,k)
folders = subfolders(source);
if dataset == "Faces94"
    groups = folders;
    folders = strings(0,1);
    for group = groups'
        folders = [folders; subfolders(group)]; %#ok<AGROW>
    end
elseif dataset == "ORL"
    [~,names] = fileparts(folders);
    folders = folders(startsWith(names,"s"));
    folders = numericOrder(folders);
end
paths = strings(count*k,1);
labels = zeros(count*k,1);
c = 0;
for folder = folders'
    files = dir(folder);
    names = string({files(~[files.isdir]).name})';
    switch dataset
        case "ORL"
            names = numericOrder(names(endsWith(lower(names),".pgm")));
            assert(numel(names)==k,'Expected %d PGM files in %s.',k,folder);
        case "GT"
            names = sort(names(endsWith(lower(names),".jpg")));
        case "Faces94"
            valid = endsWith(lower(names),[".jpg",".jpeg",".png",".bmp",".pgm",".gif"]);
            names = numericOrder(names(valid));
            if numel(names)<k, continue; end
    end
    c = c+1;
    assert(c<=count && numel(names)>=k,'Unexpected sample count in %s.',folder);
    rows = (c-1)*k + (1:k);
    paths(rows) = fullfile(folder,names(1:k));
    if dataset == "GT"
        [~,subject] = fileparts(folder);
        labels(rows) = str2double(regexp(subject,'\d+','match','once'));
    else
        labels(rows) = c;
    end
    if dataset=="Faces94" && c==count, break; end
end
assert(c==count,'Expected %d eligible folders in %s, found %d.',count,source,c);
end

function paths = subfolders(parent)
entries = dir(parent);
names = string({entries([entries.isdir]).name})';
names = names(names~="." & names~="..");
[~,order] = sort(lower(names));
paths = fullfile(parent,names(order));
paths = paths(:);
end

function paths = numericOrder(paths)
if isempty(paths), return; end
[~,names] = fileparts(paths);
parts = regexp(cellstr(names),'\d+','match');
width = max(cellfun(@numel,parts));
if width == 0, return; end
keys = -ones(numel(parts),width);
for j = 1:numel(parts)
    keys(j,1:numel(parts{j})) = str2double(parts{j});
end
[~,order] = sortrows(keys);
paths = paths(order);
end

function pixels = resizeImage(img,hw)
% Separable Lanczos-3 with 8-bit rounding after each pass.
persistent wx wy dims
current = [size(img,1) size(img,2) hw];
if ~isequal(current,dims)
    wx = weights(current(2),hw(2));
    wy = weights(current(1),hw(1));
    dims = current;
end
assert(isa(img,'uint8'),'Expected an 8-bit image.');
pixels = zeros([hw size(img,3)]);
for channel = 1:size(img,3)
    tmp = uint8(double(img(:,:,channel))*wx');
    pixels(:,:,channel) = double(uint8(wy*double(tmp))) / 255;
end
end

function w = weights(n,m)
% Truncate the kernel at the image boundary and renormalize each row.
scale = n/m;
x = ((1:n)-0.5 - ((1:m)'-0.5)*scale) / max(1,scale);
w = zeros(m,n);
z = pi*x(abs(x)<3 & x~=0);
w(abs(x)<3 & x~=0) = (sin(z)./z).*(sin(z/3)./(z/3));
w(x==0) = 1;
w = sparse(round((w./sum(w,2))*2^22)/2^22);
end
