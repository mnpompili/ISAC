# ISAC: Identification of Synchronously Active Cells

**ISAC** is an open-source MATLAB toolbox, with a Python port, that detects cell assemblies in high-density extracellular recordings. It finds every group of neurons that fire together above chance: it searches iteratively through all combinations of recorded units and works directly on spike times, without binning.

This repository accompanies the article *Identification of Synchronously Active Cells (ISAC) to study the activity of cell assemblies* (Makdah, Bozzo, Wiener, Todorova & Pompili, 2026; see [Citation](#citation)). It contains:

- the ISAC code (MATLAB, and a Python port in [`Python/isac`](Python/isac));
- the code that generates the simulated data sets of the article, and one example data set of each simulation type;
- [`score_assembly_detection.m`](score_assembly_detection.m), which scores any assembly detection method against the ground truth of the simulations, with the measures of the article.

## Contents

- [Detection of cell assemblies](#detection-of-cell-assemblies)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Options](#options)
- [Assembly activations](#assembly-activations)
- [Merging fragmented assemblies](#merging-fragmented-assemblies)
- [Simulated data](#simulated-data)
- [Benchmarking detection methods](#benchmarking-detection-methods)
- [Python version](#python-version)
- [Repository structure](#repository-structure)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

## Detection of cell assemblies

ISAC looks for **SAC assemblies** (groups of Synchronously Active Cells). Every member of a SAC assembly must pass two criteria:

- **Affinity**: the neuron fires with the rest of the group (moments when all the other members are active within the synchrony window Δt) more often than the rest of the population does. Fluctuations of the global firing rate therefore cannot create an assembly.
- **Unity**: the neuron fires with the whole group more often than with any part of it. For the group ABCD, neuron A must fire more with the joint activations of BCD than with those of BC, CD or BD alone. Co-activations of smaller subsets therefore cannot explain the assembly, and overlapping assemblies (for example ABCD and CDEF) are not merged.

Both criteria are two-proportion z-tests, passed when z exceeds the threshold (2.57 by default, p < 0.01; in the article this gave an estimated false-positive rate of about 0.2 %). Spike trains are not binned: spikes of different neurons belong to the same activation when they occur within Δt.

**The search.** ISAC first tests every combination of three neurons. Each triplet that passes both criteria is then extended: every four-neuron group that contains it is tested, and so on, one neuron at a time, until no group can be extended. Each candidate is tested on its own, so overlapping assemblies are all reported and a neuron can belong to any number of assemblies. ISAC returns the largest assemblies found: an assembly contained in a larger detected one is not listed separately.

ISAC needs only two parameters: the synchrony window Δt (`windowSize`) and the z threshold. The article used Δt = 30 ms for the simulations and 150 ms (theta timescale) for hippocampal recordings.

ISAC is an exhaustive search, so it is slower than projection methods such as PCA or ICA. Its runtime grows about linearly with recording length, and faster with the number of neurons.

## Installation

**Requirements**

- MATLAB with the Statistics and Machine Learning Toolbox (`ISAC.m` uses `combnk`, and the simulation scripts use `randsample`).
- Optional: the Parallel Computing Toolbox. The main loops of ISAC are `parfor` loops: they run in parallel when it is installed, and as ordinary loops otherwise.

**Setup**

1. Clone the repository:
   ```
   git clone https://github.com/mnpompili/ISAC.git
   ```
2. Add it to the MATLAB path (the `private` folder is found automatically). To generate simulations, also add `Simulations`.
   ```matlab
   addpath('/path/to/ISAC')
   ```
3. Compile the C (MEX) functions in `private` once, unless you are on 64-bit Linux: compiled versions are included only for 64-bit Linux (`.mexa64`). On Windows or macOS, set up a C compiler for MATLAB (`mex -setup`), then run:
   ```matlab
   cd /path/to/ISAC/private
   mex ExclusiveCountInIntervals.c
   mex commonIntervals_fast.c
   mex commonIntervals_min.c
   mex commonIntervals_max.c
   mex CountInIntervals.c
   mex FindInInterval.c
   ```

## Quick start

```matlab
% spikes: one row per spike, [time (s), unit ID], with unit IDs from 1 to N
windowSize = 0.03;                                   % synchrony window Δt, in s
assemblies = ISAC(spikes, windowSize);               % one row per assembly, one column per unit
activations = FindActivations(spikes, assemblies, windowSize);   % activations of each assembly
```

`assemblies` is a binary matrix with one row per assembly and one column per unit (column k is unit k): `find(assemblies(i,:))` lists the members of assembly i.

[`test_script.m`](test_script.m) shows a complete example, including how to detect assemblies only within periods of interest (running, ripples, etc.) and then find their activations over the whole recording.

To try ISAC on a simulated recording with known assemblies:

```matlab
S = load(fullfile('Simulations', 'exampleSimulations', ...
    'exampleSimulations_poissonBackground', 'poisson_2.mat'));
sim = S.poisson_2;                     % 50 neurons, 20 assemblies of 5 neurons, 60 min
assemblies = ISAC(sim.spikes, 0.03);
score_assembly_detection(assemblies, sim.groundTruthAssemblies)   % exact matches, F-score...
```

## Options

```matlab
assemblies = ISAC(spikes, windowSize, 'Name', Value, ...)
```

| Option | Default | Description |
|---|---|---|
| `threshold` | 2.57 | z threshold of both criteria (p < 0.01). Two values, `[affinity unity]`, set a different threshold for each criterion. |
| `nMin` | 1 | Minimum number of activations of an assembly. |
| `minSize` | 3 | Smallest number of neurons in a returned assembly. |
| `maxSize` | number of units | Largest number of neurons in an assembly. |
| `groupID` | all units in group 1 | Group of each unit (brain region, cell type, etc.): a vector with one value per unit. |
| `constraints` | `{}` | Groups the assemblies must include, using `groupID`. `{[2]}`: at least one unit from group 2. `{[1 2]}`: units from both groups 1 and 2. `{[1 2], 4}`: either kind. |
| `verbose` | `false` | Show progress messages. |

For example, to detect only cross-structural assemblies, as for the prefrontal–amygdala assemblies of the article:

```matlab
% region(k) = 1 for prefrontal units and 2 for amygdala units
assemblies = ISAC(spikes, 0.03, 'groupID', region, 'constraints', {[1 2]});
```

## Assembly activations

```matlab
activations = FindActivations(spikes, assemblies, windowSize)
```

`FindActivations` finds all-or-none activations: moments when every member of an assembly fires at least one spike within `windowSize`. It returns one cell per assembly (row of `assemblies`), with the `[start stop]` times of its activations. As for detection, spikes are not binned.

## Merging fragmented assemblies

A large assembly can be detected as several overlapping fragments, for example ABC, ABD, ACD and BCD instead of ABCD. The optional defragmentation step merges such fragments into the larger assembly when the merged group passes the affinity criterion:

```matlab
merged = DefragmentSAC(assemblies, spikes, windowSize, threshold, nMin, verbose, tolerance);
% e.g. merged = DefragmentSAC(assemblies, spikes, 0.03, 2.57, 1, false, 0.1);
```

`threshold` is the z threshold of the affinity test for merged groups. `tolerance` is the largest fraction of the merged group's three-neuron subsets that may be missing from the detected assemblies (default 0; the article used 0.1). While it runs, `DefragmentSAC` saves intermediate results in `temp-defragmented-*.mat` files in the current folder.

## Simulated data

The article compares ISAC with other assembly detection methods (PCA, ICA, STC, MSCD, CAD, HMM, seqNMF and SPADE) on simulated recordings, in which assemblies with known members (the ground truth) are embedded in background activity. The code that generates them is in [`Simulations`](Simulations).

**Background activity**

- **Poisson**: every neuron fires as a stationary Poisson process at 2 Hz ([`script_createPoissonSimulations.m`](Simulations/script_createPoissonSimulations.m); Figures 4 and 6A of the article).
- **Shuffled prefrontal recording**: the spikes of a recording of the rat prefrontal cortex ([`Peyrache2009_spikes.mat`](Simulations/Peyrache2009_spikes.mat); Peyrache et al. 2018, session 181020), with the neuron identities shuffled across spikes. This keeps the varied firing rates and the non-stationary population fluctuations of real recordings, but removes their correlations ([`script_createShuffledSimulations.m`](Simulations/script_createShuffledSimulations.m); Figures 5 and 6B).

**Assemblies.** At each activation of an assembly, each member fires a number of spikes proportional to its firing rate (2 spikes for a neuron firing at 2 Hz, at least 1), jittered within a 30 ms window around the activation time. For each added spike, a background spike of the same neuron is removed, so firing rates do not change. Neurons can belong to several assemblies, and no assembly is contained in another.

The baseline simulation has 50 neurons and 20 assemblies of 5 neurons, lasts 60 min, and each assembly is activated 2 times per minute, at random times. The other simulations vary one parameter: the number of assemblies, their size, their activation rate or the recording length. In the melody simulations, 20 neurons form 4 overlapping assemblies that respond to the first eight notes of Beethoven's 5th symphony, played 1 to 12 times per minute for 20 minutes.

### Example data sets

[`Simulations/exampleSimulations`](Simulations/exampleSimulations) holds one data set of each of the 53 simulation types, numbered as in Supplementary Table 3 of the article, for each background:

- `exampleSimulations_poissonBackground/poisson_<k>.mat`
- `exampleSimulations_shuffledRealRecordingBackground/shuffled_<k>.mat`

Each file contains one struct, `poisson_<k>` or `shuffled_<k>`, with the fields:

| Field | Content |
|---|---|
| `spikes` | One row per spike: `[time (s), neuron ID]` |
| `groundTruthAssemblies` | Neurons × assemblies, 1 = member: one **column** per assembly |
| `simulation` | k, the simulation number (1 to 53) |
| `whichSimulation` | The condition code used by the simulation scripts |
| `rngCounter` | The random seed |

| k | Varied parameter | Values |
|---|---|---|
| 1–8 | Number of assemblies | 10, 20, 35, 50, 75, 100, 150, 200 |
| 9–17 | Assembly size (neurons) | 3, 4, 5, 6, 7, 8, 10, 12, 15 |
| 18–27 | Recording length (min) | 10, 20, 30, …, 100 |
| 28–41 | Activations per minute | 0.05, 0.1, 0.2, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 7, 10 |
| 42–53 | Melody, played per minute | 1, 2, 3, …, 12 (20 to 240 times in 20 min) |

Simulation 2 is the baseline. In simulations 9–17, the number of assemblies changes with their size (67, 33, 20, 13, 10, 7, 4, 3 and 2 assemblies), so that the total number of neuron pairs within assemblies stays about the same.

### Generating new data sets

Each script makes one data set, in the variables `spikes` and `groundTruthAssemblies`. Set the condition with `whichSimulation` and the random seed with `rngCounter` before running it (in `script_createShuffledSimulations.m` they are set in its first lines). The condition codes are listed at the top of each script; they are not the numbers k of the example files, which store both. [`saveExampleSimulations.m`](Simulations/saveExampleSimulations.m) shows how the example data sets were made.

## Benchmarking detection methods

[`score_assembly_detection.m`](score_assembly_detection.m) scores a detection against the ground truth, with the measures of the article. It is a single file with no dependency, so it can also be copied next to your own code.

```matlab
s = score_assembly_detection(detected, groundTruth)   % F-score, precision, recall, counts
score_assembly_detection(detected, groundTruth)       % prints a report
score_assembly_detection                              % runs a small worked example
```

- `detected`: the assemblies found by a method. ISAC's output can be given as it is (one row per assembly); one column per assembly also works, as the orientation is recognised from the number of neurons. Membership can be binary, or weights (PCA, ICA, seqNMF, HMM, etc.): then each assembly's weights are z-scored, and the neurons with z > 2 are members, as in the article (option `'zThreshold'`).
- `groundTruth`: the `groundTruthAssemblies` of a simulation (one column per assembly).

Each detected assembly is classified as:

- **exact** (true positive): the same neurons as a ground-truth assembly, none missing and none extra;
- **partial**: part of a single ground-truth assembly, with some members missing;
- **false positive**: not contained in any single ground-truth assembly (it mixes neurons of several assemblies, or includes neurons outside them).

Ground-truth assemblies without an exact match are **missed** (false negatives). Then

```
precision = exact / (exact + false positives)
recall    = exact / number of ground-truth assemblies
F-score   = 2 × precision × recall / (precision + recall)
```

Partial detections count as neither true nor false positives, and the same assembly detected twice counts once. The script also scores neuron pairs, as in the pair-level analysis of the article: a pair of neurons in the same detected assembly is a true positive when they are also in the same ground-truth assembly, and a false positive otherwise. It also accepts cell arrays of data sets (for example conditions × repetitions) and then returns one array per measure.

To score a method on all the example data sets of one background:

```matlab
folder = fullfile('Simulations', 'exampleSimulations', 'exampleSimulations_poissonBackground');
F = nan(53, 1);
for k = 1:53
    name = sprintf('poisson_%d', k);
    S = load(fullfile(folder, [name '.mat']));
    detected = ISAC(S.(name).spikes, 0.03);           % or the output of your method
    s = score_assembly_detection(detected, S.(name).groundTruthAssemblies);
    F(k) = s.Fscore;
end
```

The article reports the mean over 15 data sets of each condition. The repository has one example per condition, so the F-score of a single data set varies around those means; run the simulation scripts with other seeds (`rngCounter`) to make more.

## Python version

[`Python/isac`](Python/isac) is a Python port of ISAC, by Pietro Bozzo, also available on PyPI:

```
pip install isac
```

```python
from isac import isac

# spikes: array of shape (n_spikes, 2), [time, unit ID], with unit IDs from 1
assemblies = isac(spikes, 0.03)
```

It returns a boolean array with one row per assembly and one column per unit (column k is unit k + 1). `defragment` is the port of `DefragmentSAC`. Group constraints (`groupID` and `constraints`) are not in the Python version yet. See [`Python/isac/README.md`](Python/isac/README.md).

## Repository structure

```
ISAC.m                      assembly detection
FindActivations.m           activation times of detected assemblies
DefragmentSAC.m             optional merging of fragmented assemblies
SplitAssemblies.m           all sub-assemblies of a given size
commonIntervals.m           times when a given number of neurons fire within a window
score_assembly_detection.m  scoring against the ground truth (F-score, precision, recall)
test_script.m               example of use
private/                    helper functions and C (MEX) sources
Simulations/                simulation scripts, background recording, example data sets
Python/isac/                Python port
```

## Citation

If you use ISAC, its simulations or its benchmarking code, please cite:

> Makdah G, Bozzo P, Wiener SI, Todorova R, Pompili MN (2026). Identification of Synchronously Active Cells (ISAC) to study the activity of cell assemblies. *[Journal and DOI to be added]*

```bibtex
@article{Makdah2026ISAC,
  title   = {Identification of Synchronously Active Cells ({ISAC}) to study the activity of cell assemblies},
  author  = {Makdah, Gabriel and Bozzo, Pietro and Wiener, Sidney I. and Todorova, Ralitsa and Pompili, Marco N.},
  journal = {TO BE ADDED},
  year    = {2026},
  doi     = {TO BE ADDED}
}
```

## License

ISAC is free software, distributed under the GNU General Public License, version 3 or later. Several helper functions in `private` come from FMAToolbox (Michaël Zugaro), also under the GPL.

## Contact

Please report bugs and ask questions in the [GitHub issues](https://github.com/mnpompili/ISAC/issues). Corresponding authors: Marco N. Pompili (marco.pompili@univ-amu.fr) and Ralitsa Todorova (ralitsa.todorova@college-de-france.fr).

Written by Gabriel Makdah & Ralitsa Todorova. Python port by Pietro Bozzo.
