function value = file_sha256(path)
fid = fopen(path, 'rb');
assert(fid >= 0, 'Cannot open input file: %s', path);
cleanup = onCleanup(@() fclose(fid));
digest = java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    block = fread(fid, 1024 * 1024, '*uint8');
    if ~isempty(block), digest.update(typecast(block, 'int8')); end
end
value = lower(reshape(dec2hex(typecast(digest.digest(), 'uint8'), 2)', 1, []));
end

