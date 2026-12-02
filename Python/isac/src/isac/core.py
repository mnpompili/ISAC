import scipy.stats
from .helpers import *
__all__ = ["isac","defragment","compile_numba"]


def isac(spikes, window:float, threshold=None, n_min:int=None, max_size:int=None, min_size:int=None,
         constraints=None, chunk_size:int=None, verbose:bool=True):
    """Find groups of neurons that tend to fire together: assemblies

    Every triplet of neurons is tested first, valid groups are then extended one unit
    at a time, and each extended group is re-confirmed for all of its members

    Parameters
    ----------
    spikes : array_like, shape (n_spikes, 2)
        Columns are [timestamp, unit_id]. Unit ids are positive integers
        (1-based). Ids with no spikes are kept as silent units.
    window : float
        Assembly timescale: the largest time span allowed between the
        spikes of an assembly for them to count as one activation.
    threshold : float or (float, float), optional
        Z-score cutoff(s). Default: 2.5758 (two-sided 1%, equal to
        sqrt(2) * erfcinv(0.01) in MATLAB). A scalar is used for both
        criteria. With two values, the first is the "affinity" criterion
        (the unit fires more within the assembly's activations than the
        non-member population does) and the second is the "unity" criterion
        (the unit fires more within complete activations than within
        activations missing one member).
    n_min : int, optional
        Minimum number of activations a group needs to be tested for extension. Default: 1.
    max_size : int, optional
        Largest number of units allowed in an assembly. Default: the number of units.
    min_size : int, optional
        Smallest number of units an assembly must have to be returned. Default: 3.
    group_id : array_like of int, shape (n_units,), optional
        Group label for each unit (e.g., cell type or region). Default: all units in group 1. IMPLEMENT
    constraints : list of array_like, optional
        Group constraints for the assemblies to look for. `[[2]]` means
        at least one member from group 2, `[[1, 2, 3]]` means members from
        groups 1, 2 and 3 together, and `[[1, 2], [4]]` combines both
        requirements. Default: none. IMPLEMENT
    verbose : bool, optional
        Print progress messages. Default: False.

    Returns
    -------
    assemblies : ndarray of bool, shape (n_assemblies, n_units)
        One row per assembly, one column per unit. Column k corresponds to
        unit id k + 1. Rows are sorted lexicographically. Assemblies
        contained in a larger assembly are removed.

    Notes
    -----
    The z-values are scores from a pooled two-proportion test on clustered and paired spike counts.
    """

    spikes = np.asarray(spikes, dtype=float).copy()
    spikes = spikes[np.lexsort((spikes[:,1], spikes[:,0]))] # sort by time, then by id
    times = np.ascontiguousarray(spikes[:,0])
    units = spikes[:,1].astype(int) - 1 # 0-based ids from here on
    n_units = units.max() + 1
    order = np.argsort(units, kind="stable") # group by unit, keep time order
    flat_times = times[order] # each unit's spikes back to back, sorted
    n_spikes = np.bincount(units, minlength=n_units) # n spikes per unit
    offsets = np.zeros(n_units + 1, dtype=np.int64)
    np.cumsum(n_spikes, out=offsets[1:]) # unit u's spike times: flat_times[offsets[u]:offsets[u+1]]

    # defaults
    if threshold is None: threshold = (scipy.stats.norm.isf(0.005),) * 2
    threshold = np.array(threshold, ndmin=1, dtype=float)
    if threshold.size == 1: threshold = np.full(2, threshold[0])
    if n_min is None: n_min = 1
    if max_size is None: max_size = n_units
    if min_size is None: min_size = 3
    if chunk_size is None: chunk_size = 10000
    n_min = int(n_min); max_size = int(max_size); min_size = int(min_size); chunk_size = int(chunk_size)

    # start with all pairs
    pairs = np.array(list(itertools.combinations(range(n_units), 2)), dtype=int).reshape(-1, 2)
    l_array = np.zeros((len(pairs), n_units), dtype=bool)
    rows = np.arange(len(pairs))
    l_array[rows, pairs[:,0]] = True
    l_array[rows, pairs[:,1]] = True

    final = []
    for cycle in range(1, max_size - 1):
        if l_array.shape[0] == 0:
            break
        verbose and print(f"Cycle {cycle}...")

        l_array0 = l_array
        n_previous = l_array0.shape[0]

        # 1. find units to skip for each parent assembly
        if cycle == 1:
            #if constraints is not None and len(constraints) > 0:
            #    skip_list = [np.array([], dtype=int)] * n_previous
            #else:
            #    # only test units with index > max(members) THIS LIST MAYBE CONTAINS MEMBERS AS WELL FOR NO REASON
            skip_list = [np.arange(np.flatnonzero(r).max() + 1) for r in l_array0]
        else:
            skip_list = skip_duplicate_extensions(l_array0)

        # 2. candidate assemblies to be extended
        verbose and print(f"  testing {n_previous} candidates for extension")
        members = np.nonzero(l_array0)[1].reshape(-1, cycle + 1)
        assembly_id, neuron_id = extend_assemblies(members, skip_list, times, units, flat_times,
                                 offsets, n_spikes, window, threshold, n_min, chunk_size)
        n_candidates = assembly_id.size

        # 3. confirm extensions
        verbose and print(f"  confirming {n_previous} assemblies")
        if n_candidates > 0:
            l_array = l_array0[assembly_id].copy()
            l_array[np.arange(n_candidates), neuron_id] = True
            passes = confirm_assemblies(members, assembly_id, neuron_id, times, units, flat_times,
                                        offsets, n_spikes, window, threshold)
            l_array = l_array[passes]
            no_branches = np.bincount(assembly_id, weights=passes, minlength=n_previous) == 0
        else:
            l_array = np.zeros((0, n_units), dtype=bool)
            no_branches = np.ones(n_previous, dtype=bool)

        # store confirmed assemblies
        final.append(l_array0[no_branches].copy())
        l_array = unique_rows_stable(l_array)
        if cycle == max_size - 2:
            final.append(l_array.copy())

    # filter by 'min_size', unique and sorted
    assemblies = np.vstack(final)
    assemblies = assemblies[assemblies.sum(axis=1) >= min_size]
    if assemblies.shape[0] == 0:
        return assemblies
    assemblies = np.unique(assemblies.astype(np.uint8), axis=0).astype(bool)

    # drop assemblies fully contained in a bigger one
    a = assemblies.astype(np.float32)
    commons = a @ a.T # pairwise overlap counts
    np.fill_diagonal(commons, 0)
    num_neurons = assemblies.sum(axis=1)
    is_included = commons == num_neurons[:,None] # row i contained in col j
    assemblies = assemblies[~is_included.any(axis=1)]

    return assemblies


def defragment(orig_assemblies, spikes, window, threshold=np.inf, n_min=0, verbose=False, tolerance=0.0):
    """Merge overlapping assemblies into larger ones (port of DefragmentSAC).

    orig_assemblies : bool (n_assemblies, n_units)
    threshold       : -inf skips the RateSSA test; default inf as in MATLAB
    tolerance       : fraction of missing 3-member sub-assemblies allowed
    Returns (assemblies, triplets), both bool matrices.
    """

    from_prepare = prepare_inputs(spikes, window)      # spike layout for rate_ssa
    A = np.asarray(orig_assemblies, dtype=bool)
    if A.shape[0] == 0:
        return A, np.zeros((0, A.shape[1]), dtype=bool)
    n_units = A.shape[1]
    if from_prepare.n_units != n_units:
        raise ValueError("orig_assemblies columns must equal the number of units")
    if n_units ** 3 >= 2 ** 63:
        raise ValueError("too many units for int64 triplet keys")
    P, tol = from_prepare, float(tolerance)

    # t0 = time.perf_counter()
    # def log(msg):
    #     if verbose:
    #         print(f"[{time.perf_counter() - t0:7.1f}s] {msg}")

    # ---- split every assembly into its smallest-size constituents
    sizes = A.sum(axis=1)
    cs0, max_size = int(sizes.min()), int(sizes.max())
    pieces = []
    for s in range(cs0, max_size + 1):
        rows = A[sizes == s]
        if rows.shape[0] == 0:
            continue
        mem = np.nonzero(rows)[1].reshape(-1, s).astype(np.int64)
        if s > cs0:
            ci = np.array(list(itertools.combinations(range(s), cs0)),
                          dtype=np.int64)
            mem = unique_rows(mem[:, ci].reshape(-1, cs0))
        pieces.append(mem)
    cur = unique_rows(np.concatenate(pieces))
    triplets = to_bool(cur, n_units)
    # log(f"{cur.shape[0]} {cs0}-member fragments after splitting")

    if cs0 == 3:
        N = np.int64(n_units)
        tri_keys = np.sort((cur[:, 0] * N + cur[:, 1]) * N + cur[:, 2])
    else:
        tri_keys = np.empty(0, dtype=np.int64)         # MATLAB can never match here
        print(f"WARNING: smallest assemblies have {cs0} members, not 3; the "
            "3-member clique test cannot match (as in the MATLAB)")

    set_aside = {}
    for cs in range(cs0, 101):
        assemblies = cur
        set_aside[cs] = assemblies
        # log(f"{cs}-member: {assemblies.shape[0]} assemblies")
        if assemblies.shape[0] < 2: # one assembly left, done
            break

        cand, nonext = prune(assemblies, n_units, cs, tol > 0)
        if cand.shape[0] == 0:
            break

        combos, hits = find_cliques(cand, n_units, cs, tri_keys, tol)
        if tol > 0 and combos.shape[0]:
            combos, idx = unique_rows(combos, return_index=True)
            hits = [hits[i] for i in idx]
        # log(f"{combos.shape[0]} candidate {cs + 1}-member cliques")

        if threshold == -np.inf:
            passed = np.ones(combos.shape[0], dtype=bool)
        elif combos.shape[0] == 0:
            passed = np.zeros(0, dtype=bool)
        else:
            uc, inv = unique_rows(combos, return_inverse=True)   # test each row once
            pass_u = np.fromiter(
                (rate_ssa(r, P, window, threshold, n_min) for r in uc),
                dtype=bool, count=uc.shape[0])
            passed = pass_u[inv]

        keep = np.ones(cand.shape[0], dtype=bool)
        if passed.any():
            keep[np.concatenate([h for h, p in zip(hits, passed) if p])] = False
        new = combos[passed]
        set_aside[cs] = np.concatenate([cand[keep], *nonext])
        # log(f"{new.shape[0]} cliques passed; {set_aside[cs].shape[0]} set aside")
        if new.shape[0] == 0:
            break
        cur = new

    blocks = [to_bool(set_aside[c], n_units)
              for c in sorted(set_aside) if set_aside[c].shape[0]]
    return merge_assemblies(np.concatenate(blocks)), triplets


def compile_numba():

    # tiny dataset: 3 units, a few spikes each (sorted by time, then id)
    times = np.array([0.10, 0.11, 0.12, 0.50, 0.51, 0.52], dtype=np.float64)
    units = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    n_units = 3; window = 0.05; threshold = np.array([2.0, 2.0]); n_min = 3

    order = np.argsort(units, kind="stable")
    flat_times = times[order]
    n_spikes = np.bincount(units, minlength=n_units)
    offsets = np.zeros(n_units + 1, dtype=np.int64)
    np.cumsum(n_spikes, out=offsets[1:])

    # 1. extension
    members_2d = np.arange(2, dtype=np.int64)[None,:]
    skip_ptr = np.zeros(2, dtype=np.int64)
    skip_idx = np.zeros(0, dtype=np.int64)
    z = np.empty((1, n_units))
    extend_parallel(times, units, flat_times, offsets, n_spikes, members_2d,
                     skip_ptr, skip_idx, window, threshold[0], n_min, z)

    # 2. confirmation
    assembly_id = [0]; neuron_id = np.array([2])
    cand = np.ascontiguousarray(np.concatenate([members_2d[assembly_id], neuron_id[:,None]], axis=1))
    passes = np.empty(cand.shape[0], dtype=np.bool_)
    confirm_parallel(times, units, flat_times, offsets, n_spikes, cand,
                 neuron_id.astype(np.int64), window, threshold[0], threshold[1], False, passes)

    return