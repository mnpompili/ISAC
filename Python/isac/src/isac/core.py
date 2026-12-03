from .helpers import *
import time
__all__ = ["isac","defragment","compile_numba"]


def isac(spikes, window:float, threshold=None, n_min:int=None, max_size:int=None, min_size:int=None,
         group_id=None, constraints=None, chunk_size:int=None, verbose:bool=None):
    """Find groups of neurons that tend to fire together: neuronal assemblies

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
        Z-score cutoff(s). Default: 2.5758 (two-sided 1%, equal to sqrt(2) * erfcinv(0.01)
        in MATLAB). A scalar is used for both criteria. With two values, the first is the "affinity"
        criterion (the unit fires more within the assembly's activations than the non-member
        population does) and the second is the "unity" criterion (the unit fires more within complete
        activations than within activations missing one member).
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
    chunk_size : int, optional
        Used in the parallel computation to determine which candidates assemblies to extend,
        increase to improve performance at the cost of memory usage. Default: 10000.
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

    times, units, n_units, flat_times, offsets, n_spikes = prepare_spikes(spikes)
    window, threshold, n_min, max_size, min_size, chunk_size = parse_isac_inputs(n_units, window, threshold,
        n_min, max_size, min_size, group_id, constraints, chunk_size)

    log = lambda msg: print(msg) if verbose else None
    log('Detecting assemblies, starting with triplets')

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
        log(f"Cycle {cycle}...")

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
        log(f"  testing {n_previous} candidates for extension")
        members = to_members(l_array0, cycle + 1)
        assembly_id, neuron_id = extend_assemblies(members, skip_list, times, units, flat_times,
                                 offsets, n_spikes, window, threshold, n_min, chunk_size)
        n_candidates = assembly_id.size

        # 3. confirm extensions
        log(f"  confirming {n_candidates} assemblies")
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

    # filter by 'min_size'
    assemblies = np.vstack(final)
    assemblies = assemblies[assemblies.sum(axis=1) >= min_size]
    if assemblies.shape[0] == 0:
        return assemblies

    # uniqe + drop assemblies fully contained in a bigger one
    return merge_assemblies(assemblies, chunk=chunk_size)


def defragment(assemblies, spikes, window:float, threshold:float=None, n_min:int=None,
               tolerance:float=None, verbose:bool=None):
    """Merge overlapping assemblies into larger ones

    Smaller overlapping assemblies are combined iteratively into larger ones ("cliques") if: 1. the merged
    group is built from compatible sub-assemblies and 2. it still passes the co-activation test

    Parameters
    ----------
    assemblies : array_like of bool, shape (n_assemblies, n_units)
        One row per assembly, one column per unit (column k is unit id k + 1, as returned
        by `isac`). Every assembly must have at least 3 members.
    spikes : array_like, shape (n_spikes, 2)
        Columns are [timestamp, unit_id], unit ids 1-based. The number of
        units must equal the number of columns of `assemblies`.
    window : float
        Assembly timescale used to evaluate co-activation (see `isac`).
    threshold : float, optional
        Z-score cutoff for a candidate merged assembly (affinity criterion only: each member must
        fire more within the activations of the other members than the non-member population does).
        Default: 2.5758 (two-sided 1%, equal to sqrt(2) * erfcinv(0.01) in MATLAB). Pass -inf to skip
        the statistical test and accept all cliques.
    n_min : int, optional
        Minimum number of activations required for each member's test. Default: 0.
    verbose : bool, optional
        Print progress messages. Default: False.
    tolerance : float, optional
        Fraction (0 to 1) of a candidate's 3-member sub-assemblies allowed
        to be missing from the initial fragments. Default: 0.

    Returns
    -------
    assemblies : ndarray of bool, shape (n_merged, n_units)
        Final assemblies, with duplicates and contained assemblies removed.
    triplets : ndarray of bool, shape (n_triplets, n_units)
        The initial lowest-order fragments used to build cliques.
    """

    times, units, n_units, flat_times, offsets, n_spikes = prepare_spikes(spikes)
    assemblies, window, threshold, n_min, tolerance = parse_defrag_inputs(n_units, assemblies, window,
                                                                          threshold, n_min, tolerance)
    if assemblies.shape[0] == 0:
        return assemblies, np.zeros((0, assemblies.shape[1]), dtype=bool)

    t0 = time.perf_counter()
    def log(msg, toc=True):
        if verbose: print(f"  [{time.perf_counter() - t0:7.1f}s] {msg}") if toc else print(msg)
    log(f"Defragmenting {assemblies.shape[0]} assemblies", False)

    # split every assembly into its smallest-size constituents
    sizes = assemblies.sum(axis=1)
    min_size = int(sizes.min()); max_size = int(sizes.max())
    pieces = []
    for size in range(min_size, max_size + 1):
        rows = assemblies[sizes == size]
        if rows.shape[0] == 0:
            continue
        mem = to_members(rows, size)
        if size > min_size:
            ci = np.array(list(itertools.combinations(range(size),min_size)), dtype=np.int64)
            mem = unique_rows(mem[:,ci].reshape(-1, min_size))
        pieces.append(mem)
    current = unique_rows(np.concatenate(pieces))
    triplets = to_bool(current, n_units)

    if min_size == 3:
        N = np.int64(n_units)
        tri_keys = np.sort((current[:,0] * N + current[:,1]) * N + current[:,2])
    else:
        tri_keys = np.empty(0, dtype=np.int64)         # MATLAB can never match here !!
        print(f"WARNING: smallest assemblies have {min_size} members, not 3; the "
            "3-member clique test cannot match (as in the MATLAB)")

    set_aside = {}
    for size in range(min_size, 101):
        asmb = current
        set_aside[size] = asmb # in case no candidates pass
        log(f"{size}-member: {asmb.shape[0]} fragments", False)
        if asmb.shape[0] < 2: # one assembly left, done
            break

        # prune candidates
        cand, non_extend = prune(asmb, n_units, size, tolerance > 0)
        if cand.shape[0] == 0:
            break

        # find possible cliques
        cliques, hits = find_cliques(cand, n_units, size, tri_keys, tolerance)
        if tolerance > 0 and cliques.shape[0]:
            cliques, idx = unique_rows(cliques, return_index=True)
            hits = [hits[i] for i in idx]
        log(f"{cliques.shape[0]} candidate {size + 1}-member cliques")

        # confirm cliques
        if threshold == -np.inf:
            passed = np.ones(cliques.shape[0], dtype=bool)
        elif cliques.shape[0] == 0:
            passed = np.zeros(0, dtype=bool)
        else:
            cliques_u, inv = unique_rows(cliques, return_inverse=True) # test each row once
            pass_u = rate_cliques(cliques_u, times, units, flat_times, offsets, n_spikes,
                             window, threshold, n_min)
            passed = pass_u[inv]

        keep = np.ones(cand.shape[0], dtype=bool)
        if passed.any():
            keep[np.concatenate([h for h, p in zip(hits, passed) if p])] = False
        new = cliques[passed]
        set_aside[size] = np.concatenate((cand[keep], non_extend))
        log(f"{new.shape[0]} cliques passed; {set_aside[size].shape[0]} assemblies set aside")
        if new.shape[0] == 0:
            break
        current = new

    blocks = [to_bool(set_aside[c],n_units) for c in sorted(set_aside) if set_aside[c].shape[0]]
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
    members = np.arange(2, dtype=np.int64)[None,:]
    skip_ptr = np.zeros(2, dtype=np.int64)
    skip_idx = np.zeros(0, dtype=np.int64)
    z = np.empty((1, n_units))
    extend_parallel(times, units, flat_times, offsets, n_spikes, members,
                     skip_ptr, skip_idx, window, threshold[0], n_min, z)

    # 2. confirmation
    assembly_id = [0]; neuron_id = np.array([2])
    cand = np.ascontiguousarray(np.concatenate([members[assembly_id], neuron_id[:,None]], axis=1))
    passes = np.empty(cand.shape[0], dtype=np.bool_)
    confirm_parallel(times, units, flat_times, offsets, n_spikes, cand,
                 neuron_id.astype(np.int64), window, threshold[0], threshold[1], passes)

    # 3. defragmentation
    rate_cliques_parallel(times, units, flat_times, offsets, n_spikes, members, window,
                          threshold[0], n_min, passes)

    return