function S = score_assembly_detection(detected, groundTruth, varargin)
%SCORE_ASSEMBLY_DETECTION  Score detected cell assemblies against the ground truth
% of a simulation, with the measures of the ISAC article: F-score, precision,
% recall, exact / partial / false-positive assemblies, and neuron pairs.
% One stand-alone file (MATLAB or GNU Octave, no toolbox needed).
%
%   S = score_assembly_detection(detected, groundTruth)
%   S = score_assembly_detection(detected, groundTruth, 'zThreshold', 1)
%   score_assembly_detection(detected, groundTruth)   % no output: prints a report
%   score_assembly_detection                          % runs a small worked example
%
% INPUTS
%   detected     the assemblies found by a method. Either one row per assembly
%                (as returned by ISAC) or one column per assembly: the
%                orientation is recognised from the number of neurons in
%                groundTruth (see the 'assemblies' option). Membership is
%                - binary (logical, 0/1 or integers): non-zero = member, or
%                - weights (any non-integer value, e.g. PCA, ICA, seqNMF, HMM):
%                  each assembly's weights are z-scored across neurons, and the
%                  neurons with z > zThreshold are the members.
%                [] (or an empty result such as zeros(0, nNeurons)) means that
%                nothing was detected: F-score 0.
%   groundTruth  neurons x assemblies, 0/1, one column per assembly, like the
%                groundTruthAssemblies field of the simulated data sets.
%
%   Both can also be cell arrays of data sets (e.g. conditions x repetitions).
%   Every measure in S is then an array of that size, NaN where a cell of
%   detected is [] (data set missing) or a cell of groundTruth is empty.
%
% OPTIONS (name-value pairs)
%   'zThreshold'  z-score threshold for weights. Default 2, as in the article.
%   'weights'     'auto' (default: weights if any value is not an integer),
%                 true or false.
%   'minSize'     ignore detected assemblies with fewer neurons. Default 1.
%   'assemblies'  'auto' (default), 'rows' or 'columns': how assemblies are
%                 laid out in detected. 'auto' uses the dimension that matches
%                 the number of neurons; if both do (square matrix), it takes
%                 one row per assembly, as ISAC returns, and warns.
%
% SCORING
%   1. The detection is binarised as above. Empty assemblies are dropped, and
%      assemblies with the same neurons are counted once.
%   2. Each detected assembly is
%        exact           identical to a ground-truth assembly (true positive),
%        partial         inside a ground-truth assembly, but incomplete,
%        false positive  not inside any single ground-truth assembly (it has
%                        neurons from outside, or it mixes two assemblies).
%   3. Missed (false negatives): ground-truth assemblies without an exact match.
%   4. precision = exact / (exact + false positives)
%      recall    = exact / number of ground-truth assemblies
%      F-score   = 2 * precision * recall / (precision + recall)
%                = exact / (exact + (false positives + missed) / 2)
%      Partial detections count neither as true nor as false positives.
%   5. Neuron pairs: a pair of neurons is detected when both are in the same
%      detected assembly. It is exact when they are also in the same
%      ground-truth assembly, and a false positive otherwise.
%
% OUTPUT  S, a struct with the fields
%   Fscore, precision, recall     NaN when undefined (e.g. precision when there
%                                 is no exact and no false-positive assembly)
%   exact, partial, falsePositive, falseNegative, nDetected, nGroundTruth
%   exactPairs, falsePositivePairs, falseNegativePairs, nDetectedPairs,
%   nGroundTruthPairs
%   zscored      1 if the detection was taken as weights (z-scored), else 0
%   and, for a single data set only:
%   assemblies   the binary assemblies that were scored (neurons x nDetected)
%   column       their position (row or column) in 'detected'
%   type         'exact', 'partial' or 'false positive', one per assembly
%
% EXAMPLE: ISAC on the baseline example simulation (Poisson background)
%   S = load(fullfile('Simulations', 'exampleSimulations', ...
%       'exampleSimulations_poissonBackground', 'poisson_2.mat'));
%   assemblies = ISAC(S.poisson_2.spikes, 0.03);
%   score_assembly_detection(assemblies, S.poisson_2.groundTruthAssemblies)
%
% This program is free software; you can redistribute it and/or modify it under
% the terms of the GNU General Public License as published by the Free Software
% Foundation; either version 3 of the License, or (at your option) any later
% version.

if nargin == 0
    S = runExample();
    if nargout == 0, clear S; end
    return
end
if nargin < 2
    error('score_assembly_detection:nargin', 'Give both detected and groundTruth.');
end
opt = parseOptions(varargin);

if iscell(detected) || iscell(groundTruth)
    if ~(iscell(detected) && iscell(groundTruth))
        error('score_assembly_detection:input', ...
            'detected and groundTruth must both be matrices or both be cell arrays.');
    end
    S = scoreCells(detected, groundTruth, opt);
    if nargout == 0, printCellSummary(S); clear S; end
else
    S = scoreOne(detected, groundTruth, opt);
    if nargout == 0, printReport(S, opt); clear S; end
end
end

% =============================================================================
function s = scoreOne(det, gt, opt)
% Score one data set (matrices).
if ~(isnumeric(gt) || islogical(gt)) || ndims(gt) > 2
    error('score_assembly_detection:input', 'groundTruth must be a neurons x assemblies matrix.');
end
gt = full(double(gt ~= 0));
nNeurons = size(gt, 1);
if ~(isnumeric(det) || islogical(det)) || ndims(det) > 2
    error('score_assembly_detection:input', 'detected must be a matrix (assemblies x neurons or neurons x assemblies).');
end

% orientation: make it neurons x assemblies
[r, c] = size(det);
switch opt.assemblies
    case 'rows'
        byRows = true;
    case 'columns'
        byRows = false;
    otherwise                                              % 'auto'
        if r == 0 && c == 0
            byRows = false;                                % []: nothing detected
        elseif r == nNeurons && c ~= nNeurons
            byRows = false;
        elseif c == nNeurons && r ~= nNeurons
            byRows = true;
        elseif r == nNeurons && c == nNeurons
            byRows = true;
            warning('score_assembly_detection:orientation', ['detected is %d x %d: taken ' ...
                'as one row per assembly, as ISAC returns. If it has one column per ' ...
                'assembly, add ''assemblies'', ''columns''.'], r, c);
        else
            error('score_assembly_detection:size', ['detected is %d x %d, but groundTruth ' ...
                'has %d neurons (rows): neither dimension of detected matches.'], r, c, nNeurons);
        end
end
if byRows, det = det'; end
if isempty(det), det = zeros(nNeurons, 0); end
if size(det, 1) ~= nNeurons
    error('score_assembly_detection:size', ['detected has %d neurons but groundTruth ' ...
        'has %d (check the ''assemblies'' option).'], size(det, 1), nNeurons);
end
det = full(double(det));
if any(~isfinite(det(:)))
    error('score_assembly_detection:input', 'detected contains NaN or Inf.');
end

% 1. binarise: weights are z-scored across neurons, membership is non-zero
if ischar(opt.weights)                                     % 'auto'
    zscored = any(det(:) ~= round(det(:)));
else
    zscored = logical(opt.weights);
end
if zscored
    mu = mean(det, 1);
    sd = std(det, 0, 1);
    sd(sd == 0) = 1;                                       % constant assembly: z = 0
    A = (det - repmat(mu, nNeurons, 1)) ./ repmat(sd, nNeurons, 1) > opt.zThreshold;
else
    A = det ~= 0;
end
A = double(A);
column = find(sum(A, 1) >= max(1, opt.minSize));          % drop empty / small ones
A = A(:, column);
if ~isempty(A)                                             % same neurons: counted once
    [~, first] = unique(A', 'rows', 'first');
    first = sort(first(:))';                               % keep the input order
    A = A(:, first);
    column = column(first);
end

% 2. exact / partial / false positive
nDet = size(A, 2);
nGT = size(gt, 2);
overlap = A' * gt;                                         % nDet x nGT shared neurons
inside = overlap == repmat(sum(A, 1)', 1, nGT);            % all its neurons are in it
same = inside & overlap == repmat(sum(gt, 1), nDet, 1);    % ... and none is missing
isExact = any(same, 2)';
isInside = any(inside, 2)';

s.Fscore = NaN;                                            % (field order of S)
s.precision = NaN;
s.recall = NaN;
s.exact = sum(isExact);
s.partial = sum(isInside & ~isExact);
s.falsePositive = sum(~isInside);
s.falseNegative = nGT - s.exact;
s.nDetected = nDet;
s.nGroundTruth = nGT;

% 3.-4. precision, recall, F-score (0/0 gives NaN)
s.precision = s.exact / (s.exact + s.falsePositive);
s.recall = s.exact / nGT;
s.Fscore = s.exact / (s.exact + (s.falsePositive + s.falseNegative) / 2);

% 5. neuron pairs (upper triangle of the co-membership matrices)
pairD = triu(sparse(A) * sparse(A') > 0, 1);
pairG = triu(sparse(gt) * sparse(gt') > 0, 1);
nBoth = nnz(pairD & pairG);
s.exactPairs = nBoth;
s.falsePositivePairs = nnz(pairD) - nBoth;
s.falseNegativePairs = nnz(pairG) - nBoth;
s.nDetectedPairs = nnz(pairD);
s.nGroundTruthPairs = nnz(pairG);

s.zscored = double(zscored);
s.assemblies = A;
s.column = column;
s.type = repmat({'partial'}, 1, nDet);
s.type(isExact) = {'exact'};
s.type(~isInside) = {'false positive'};
end

% -----------------------------------------------------------------------------
function S = scoreCells(detected, groundTruth, opt)
% Score every data set of two cell arrays (e.g. conditions x repetitions).
names = {'Fscore', 'precision', 'recall', 'exact', 'partial', 'falsePositive', ...
    'falseNegative', 'nDetected', 'nGroundTruth', 'exactPairs', 'falsePositivePairs', ...
    'falseNegativePairs', 'nDetectedPairs', 'nGroundTruthPairs', 'zscored'};
for f = 1:numel(names)
    S.(names{f}) = nan(size(detected));
end
for i = 1:size(detected, 1)
    for j = 1:size(detected, 2)
        if i > size(groundTruth, 1) || j > size(groundTruth, 2), continue; end
        d = detected{i, j};
        g = groundTruth{i, j};
        if isequal(size(d), [0 0]) || isempty(g), continue; end   % data set missing
        try
            s = scoreOne(d, g, opt);
        catch err
            error('score_assembly_detection:cell', 'Cell (%d,%d): %s', i, j, err.message);
        end
        for f = 1:numel(names)
            S.(names{f})(i, j) = s.(names{f});
        end
    end
end
end

% -----------------------------------------------------------------------------
function opt = parseOptions(args)
opt = struct('zThreshold', 2, 'weights', 'auto', 'minSize', 1, 'assemblies', 'auto');
if mod(numel(args), 2) ~= 0
    error('score_assembly_detection:options', 'Options must be name-value pairs.');
end
names = fieldnames(opt);
for k = 1:2:numel(args)
    name = args{k};
    value = args{k + 1};
    if isa(name, 'string'), name = char(name); end
    if isa(value, 'string'), value = char(value); end
    if ~ischar(name) || ~any(strcmpi(names, name))
        error('score_assembly_detection:options', ['Unknown option. The options are ' ...
            '''zThreshold'', ''weights'', ''minSize'' and ''assemblies''.']);
    end
    opt.(names{strcmpi(names, name)}) = value;
end
if ~(isnumeric(opt.zThreshold) && isscalar(opt.zThreshold))
    error('score_assembly_detection:options', 'zThreshold must be a number.');
end
if ~(isnumeric(opt.minSize) && isscalar(opt.minSize))
    error('score_assembly_detection:options', 'minSize must be a number.');
end
if ischar(opt.weights)
    if ~strcmpi(opt.weights, 'auto')
        error('score_assembly_detection:options', 'weights must be ''auto'', true or false.');
    end
elseif ~(isscalar(opt.weights) && (islogical(opt.weights) || isnumeric(opt.weights)))
    error('score_assembly_detection:options', 'weights must be ''auto'', true or false.');
end
if ~ischar(opt.assemblies) || ~any(strcmpi(opt.assemblies, {'auto', 'rows', 'columns'}))
    error('score_assembly_detection:options', 'assemblies must be ''auto'', ''rows'' or ''columns''.');
end
opt.assemblies = lower(opt.assemblies);
end

% -----------------------------------------------------------------------------
function printReport(s, opt)
if s.zscored
    how = sprintf('weights: members have z > %g', opt.zThreshold);
else
    how = 'membership: non-zero = member';
end
nG = s.nGroundTruth;
nP = s.nGroundTruthPairs;
fprintf('\n  Ground truth  %d assemblies, %d neuron pairs\n', nG, nP);
fprintf('  Detected      %d assemblies (%s)\n', s.nDetected, how);
fprintf('                        n   %% of ground truth\n');
fprintf('    exact           %5d   %5.1f\n', s.exact, 100 * s.exact / nG);
fprintf('    partial         %5d   %5.1f\n', s.partial, 100 * s.partial / nG);
fprintf('    false positive  %5d   %5.1f\n', s.falsePositive, 100 * s.falsePositive / nG);
fprintf('  Missed            %5d   %5.1f\n', s.falseNegative, 100 * s.falseNegative / nG);
fprintf('  F-score %.3f   (precision %.3f, recall %.3f)\n', s.Fscore, s.precision, s.recall);
fprintf(['  Neuron pairs: %d exact (%.1f %% of ground-truth pairs), ' ...
    '%d false positive (%.1f %%)\n\n'], s.exactPairs, 100 * s.exactPairs / nP, ...
    s.falsePositivePairs, 100 * s.falsePositivePairs / nP);
end

% -----------------------------------------------------------------------------
function printCellSummary(S)
fprintf('\n  F-score per row (condition): mean +/- SEM over its data sets\n');
for i = 1:size(S.Fscore, 1)
    F = S.Fscore(i, :);
    F = F(~isnan(F));
    if isempty(F), continue; end
    fprintf('    row %3d   %.3f +/- %.3f   (n = %d)\n', i, mean(F), ...
        std(F) / sqrt(numel(F)), numel(F));
end
fprintf('\n');
end

% -----------------------------------------------------------------------------
function S = runExample()
% 20 neurons, 3 ground-truth assemblies, 5 detected assemblies (known answers).
gt = zeros(20, 3);
gt(1:5, 1) = 1;
gt(6:10, 2) = 1;
gt(11:15, 3) = 1;
det = zeros(20, 5);
det(1:5, 1) = 1;            % = ground-truth assembly 1
det(6:8, 2) = 1;            % inside assembly 2, but incomplete
det(14:16, 3) = 1;          % neuron 16 is in no assembly
det([4 5 6], 4) = 1;        % mixes assemblies 1 and 2
det(:, 5) = det(:, 1);      % same neurons as assembly 1

opt = parseOptions({});
S = scoreOne(det, gt, opt);

fprintf('\nExample: 20 neurons, 3 ground-truth assemblies, 5 detected assemblies\n\n');
for k = 1:size(gt, 2)
    fprintf('  ground truth %d   neurons %s\n', k, mat2str(find(gt(:, k))'));
end
for k = 1:size(det, 2)
    m = find(S.column == k);
    if isempty(m)
        label = 'same neurons as an earlier assembly: counted once';
    else
        label = S.type{m};
    end
    fprintf('  detected %d       neurons %-14s -> %s\n', k, mat2str(find(det(:, k))'), label);
end
printReport(S, opt);
fprintf('  Expected: F-score = 1 / (1 + (2 + 2) / 2) = 0.333\n');
fprintf('  Your data: S = score_assembly_detection(detected, groundTruth)\n\n');
end
