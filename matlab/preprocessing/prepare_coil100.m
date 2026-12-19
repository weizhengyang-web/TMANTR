function prepare_coil100(source, outputFile)
% Recreate the 20-class RGB tensor using MATLAB's archived bicubic procedure.
assert(~isfile(outputFile),'Output already exists. Choose a new path.');
files = dir(fullfile(source, '*.png'));
objects = nan(numel(files), 1);
angles = objects;
for index = 1:numel(files)
    tokens = regexp(files(index).name, '^obj(\d+)__(\d+)\.png$', 'tokens', 'once');
    if ~isempty(tokens)
        objects(index) = str2double(tokens{1});
        angles(index) = str2double(tokens{2});
    end
end
keep = objects >= 1 & objects <= 20;
files = files(keep);
[indices, order] = sortrows([objects(keep), angles(keep)]);
gnd = repelem((1:20)', 72);
assert(isequal(indices, [gnd, repmat((0:5:355)', 20, 1)]));
fea = zeros(32, 32, 3, 1440);
for index = 1:1440
    image = imread(fullfile(source, files(order(index)).name));
    assert(isa(image, 'uint8') && isequal(size(image), [128 128 3]));
    fea(:,:,:,index) = im2double(imresize(image, [32 32], 'bicubic', 'Antialiasing', true));
end
save(outputFile, 'fea', 'gnd', '-v7.3');
end

