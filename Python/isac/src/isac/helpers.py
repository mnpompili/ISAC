import numpy as np
import itertools
import scipy.stats
import scipy.sparse
from numba import njit, prange

def prepare_spikes(spikes):

    spikes = np.asarray(spikes, dtype=np.float64)
    if spikes.ndim != 2 or spikes.shape[1] != 2:
        raise ValueError("spikes must be an (n, 2) array: [timestamp, unitID]")
    ids = spikes[:,1]
    if np.any(ids != np.round(ids)) or ids.min() < 1:
        raise ValueError("unit IDs must be positive integers (1-based)")

    spikes = spikes[np.lexsort((spikes[:,1], spikes[:,0]))] # sort by time, then by id
    times = np.ascontiguousarray(spikes[:,0])
    units = spikes[:,1].astype(np.int64) - 1 # 0-based ids from here on
    n_units = int(units.max()) + 1

    # flat times
    order = np.argsort(units, kind="stable") # group by unit, keep time order
    flat_times = np.ascontiguousarray(times[order]) # each unit's spikes back to back, sorted
    n_spikes = np.bincount(units, minlength=n_units) # n spikes per unit
    offsets = np.zeros(n_units + 1, dtype=np.int64)
    np.cumsum(n_spikes, out=offsets[1:]) # unit u's spike times: flat_times[offsets[u]:offsets[u+1]]

    return times, units, n_units, flat_times, offsets, n_spikes


def merge_assemblies(asmb, limit3=False, chunk=2000):
    """Remove duplicate assemblies and those contained in a larger one.
    asmb: bool (n_assemblies, n_units), one assembly per row.
    Rows come back sorted like MATLAB's unique(...,'rows')."""
    asmb = np.asarray(asmb, dtype=bool)
    if asmb.shape[0] == 0:
        return asmb
    asmb = np.unique(asmb.astype(np.uint8), axis=0).astype(bool) # unique + sort
    sizes = asmb.sum(axis=1)
    S = scipy.sparse.csr_matrix(asmb.astype(np.int32))
    St = S.T.tocsr()
    contained = np.zeros(asmb.shape[0], dtype=bool)
    for a in range(0, asmb.shape[0], chunk):
        O = (S[a:a+chunk] @ St).tocoo() # overlaps of rows a..a+chunk
        rows = O.row + a
        # row `rows` is contained in column `O.col` (a different, bigger row)
        hit = (O.data == sizes[rows]) & (rows != O.col)
        contained[rows[hit]] = True
    asmb = asmb[~contained]
    if limit3:
        asmb = asmb[asmb.sum(axis=1) >= 3]
    return asmb

# --- ISAC ---

def parse_isac_inputs(n_units, window, threshold, n_min, max_size, min_size, group_id, constraints, chunk_size):

    window = float(window)
    if not window > 0:
        raise ValueError("window must be a positive number")

    # threshold: scalar -> both criteria; pair -> [affinity, unity]
    if threshold is None: threshold = scipy.stats.norm.isf(0.005)
    threshold = np.atleast_1d(np.asarray(threshold, dtype=np.float64)).ravel()
    if threshold.size == 1:
        threshold = np.full(2, threshold[0])
    elif threshold.size != 2:
        raise ValueError("threshold must have 1 or 2 values")

    n_min = 1 if n_min is None else int(n_min)
    max_size = n_units if max_size is None else int(max_size)
    min_size = 3 if min_size is None else int(min_size)
    if n_min < 1:
        raise ValueError("n_min must be >= 1")
    if min_size < 2:
        raise ValueError("min_size must be >= 2")
    if max_size < min_size:
        raise ValueError("max_size must be >= min_size")
    max_size = min(max_size, n_units)
    chunk_size = 10000 if chunk_size is None else int(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    return window, threshold, n_min, max_size, min_size, chunk_size


def skip_duplicate_extensions(assemblies):
    """for each parent assembly, find units whose addition would create the same candidate as an earlier parent"""
    n_units = assemblies.shape[1]
    seen = set()
    skip = []
    for row in assemblies:
        # encode members as bool array
        base = 0
        for m in np.flatnonzero(row):
            base |= 1 << int(m)
        # encode all possible extensions (addition of 1 member), store duplicates in skip
        dup = []
        for n in range(n_units):
            if row[n]:
                continue
            key = base | (1 << n)
            if key in seen:
                dup.append(n)
            else:
                seen.add(key)
        skip.append(np.array(dup, dtype=int))
    return skip

# --- extension ---

def extend_assemblies(members, skip, times, units, flat, offsets, n_spikes, w, thr, n_min, chunk):
    """find candidate assemblies to extend
    members, skip: 0-based unit indices. times: all spike times, sorted. units: 0-based unit id per spike.
    n_spikes: n spikes per unit. thr = (thr0, thr1). Returns parent_ids, unit_ids with z >= thr1."""
    n_units = len(n_spikes); n_prev = members.shape[0]
    members = np.ascontiguousarray(members, dtype=np.int64)
    parents = []; units_out = []
    for a in range(0, n_prev, chunk):
        b = min(a + chunk, n_prev)
        lens = np.fromiter((len(skip[i]) for i in range(a, b)), np.int64, b - a)
        ptr = np.zeros(b - a + 1, dtype=np.int64)
        np.cumsum(lens, out=ptr[1:])
        idx = np.concatenate([skip[i] for i in range(a, b)]).astype(np.int64)
        z = np.empty((b - a, n_units))
        extend_parallel(times, units, flat, offsets, n_spikes, members[a:b], ptr, idx,
                        w, float(thr[0]), n_min, z)
        with np.errstate(invalid="ignore"):
            r, c = np.nonzero(z >= thr[1])
        parents.append(r + a)
        units_out.append(c)
    parents = np.concatenate(parents); units_out = np.concatenate(units_out)
    order = np.lexsort((parents, units_out)) # reproduce MATLAB's column-major order
    return parents[order], units_out[order]


@njit(cache=True, parallel=True, error_model="numpy")
def extend_parallel(times, units, flat, offsets, n_spikes, members, skip_ptr, skip_idx, w, thr0, n_min, z_out):
    """Returns z (n_units,), NaN where not tested or criterion 1 failed"""
    for i in prange(members.shape[0]):
        _extend_one(times, units, flat, offsets, n_spikes, members[i],
                    skip_idx[skip_ptr[i]:skip_ptr[i + 1]], w, thr0, n_min, z_out[i])


@njit(cache=True, nogil=True, error_model="numpy")
def _extend_one(times, units, flat, offsets, n_spikes, members, skip, w, thr0, n_min, out):
    n_units = n_spikes.shape[0]
    n_members = members.shape[0]
    out[:] = np.nan

    # assembly activations
    stimes, scodes = _stream(flat, offsets, members, -1, -1)
    starts, ends, duration = _profile(stimes, scodes, n_members, w, False)
    if starts.shape[0] < n_min: # min number of assembly activations
        return
    counts = _grouped_coverage(times, units, starts, ends, n_units) # n spikes in activations per unit

    # define candidates
    is_member = np.zeros(n_units, np.bool_)
    for m in members:
        is_member[m] = True
    n_nonmember = 0.0 # total n nonmember spikes
    count_nonmember = 0.0 # n nonmember spikes inside act
    can = np.zeros(n_units, np.bool_)
    for u in range(n_units):
        if not is_member[u]:
            n_nonmember += n_spikes[u]
            count_nonmember += counts[u]
            can[u] = n_spikes[u] > 0
    for u in skip:
        can[u] = False

    # criterion 1: p spike_i > p spikes_nonmembers inside activity windows
    candidates = np.empty(n_units, np.int64)
    n_candidates = 0
    for u in range(n_units):
        if can[u]:
            z0 = _z_test(float(counts[u]), float(n_spikes[u]), count_nonmember, n_nonmember)
            if z0 > thr0: # NaN -> False
                candidates[n_candidates] = u
                n_candidates += 1
    if n_candidates == 0:
        return

    # criterion 2: p spike_i in activity > than in incomplete activities (sub-assemblies)
    z1 = np.full((n_candidates, n_members), np.nan)
    for without in range(n_members):
        # incomplete activations (one member removed at a time)
        stimes_inc, scodes_inc = _stream(flat, offsets, members, without, -1)
        s, e, d = _profile(stimes_inc, scodes_inc, n_members - 1, w, True)
        counts_inc = _grouped_coverage(times, units, s, e, n_units)
        for ci in range(n_candidates):
            u = candidates[ci]
            c_inc = counts_inc[u] / d * duration # normalize for duration: make incomplete and complete counts comparable
            z1[ci, without] = _z_test(float(counts[u]), float(n_spikes[u]), c_inc, float(n_spikes[u])) # chi-square test

    for ci in range(n_candidates): # NaN-ignoring min, NaN if all NaN
        best = np.nan
        for without in range(n_members):
            v = z1[ci, without]
            if v == v and (best != best or v < best):
                best = v
        out[candidates[ci]] = best

# --- confirmation ---

def confirm_assemblies(members, assembly_id, unit_id, times, units, flat, offsets, n_spikes, w, thr):
    """confirm candidate extensions, Returns (n,) bool"""
    cand = np.concatenate([members[assembly_id], unit_id[:,None]], axis=1) # rows: assemblies to confirm
    passes = np.empty(cand.shape[0], dtype=np.bool_)
    confirm_parallel(times, units, flat, offsets, n_spikes, np.ascontiguousarray(cand, dtype=np.int64),
                 unit_id.astype(np.int64), w, float(thr[0]), float(thr[1]), False, passes)
    return passes


@njit(cache=True, parallel=True, error_model="numpy")
def confirm_parallel(times, units, flat, offsets, n_spikes, cand_members, new_units, w, thr0, thr1, nan_fails, passes):
    for i in prange(cand_members.shape[0]):
        passes[i] = _confirm_one(times, units, flat, offsets, n_spikes, cand_members[i],
                                 new_units[i], w, thr0, thr1, nan_fails)

@njit(cache=True, nogil=True, error_model="numpy")
def _confirm_one(times, units, flat, offsets, n_spikes, members,
                 new_unit, w, thr0, thr1, nan_fails):
    """members: sorted unit ids (size >= 3). new_unit: unit id to skip."""
    n_units = n_spikes.shape[0]
    n_members = members.shape[0]
    n_others = n_members - 1
    for jp in range(n_members):
        j = members[jp]
        if j == new_unit:
            continue

        # complete activations of the other members (no zero patch, as in MATLAB)
        stimes, scodes = _stream(flat, offsets, members, jp, -1)
        starts, ends, duration = _profile(stimes, scodes, n_others, w, False)
        counts = _grouped_coverage(times, units, starts, ends, n_units)

        count_nonmember = 0.0 # n nonmember spikes inside act
        for u in range(n_units):
            count_nonmember += counts[u]
        n_nonmember = float(times.shape[0]) # total n nonmember spikes
        for t in range(n_members):
            if t != jp:
                count_nonmember -= counts[members[t]]
                n_nonmember -= n_spikes[members[t]]
        count = float(counts[j])
        nj = float(n_spikes[j])

        # criterion 1 (non-members include j itself, as in MATLAB)
        z1 = _z_test(count, nj, count_nonmember, n_nonmember)
        if not (z1 > thr0): return False
        #if z1 < thr0 or (nan_fails and z1 != z1):
        #    return False

        # criterion 2: remove one more member at a time
        for without in range(n_others):
            pos = without if without < jp else without + 1 # position in `members`
            stimes_inc, scodes_inc = _stream(flat, offsets, members, jp, pos)
            s, e, d = _profile(stimes_inc, scodes_inc, n_others - 1, w, True)
            c = _count_unit(flat, offsets[j], offsets[j+1], s, e)
            c_inc = c / d * duration
            z2 = _z_test(count, nj, c_inc, nj)
            if not (z2 > thr1): return False
            #if z2 < thr1 or (nan_fails and z2 != z2):
            #    return False
    return True

# --- defragmentation ---

def prune(assemblies, n_units, size, relaxed):
    """find candidates assemblies to merge, drop those which have no partners or contain
    units that are not in enough cliques. size: current size. relaxed: tol > 0"""
    #candidates = assemblies; non_extendable = []
    keep = np.ones(assemblies.shape[0], dtype=bool)
    candidates = assemblies.copy()
    while True:
        n0 = candidates.shape[0]
        if n0 > 1: # VERIFY MATLAB: NaN max for a lone row
            ok = _has_partner(candidates, n_units) # drop candidates with no partner
            candidates = candidates[ok]
            keep[keep] = ok
        cnt = np.bincount(candidates.ravel(), minlength=n_units) # cnt[u]: n candidates containing unit u
        possible = cnt >= size - int(relaxed) # possible[u]: True if unit u appears in enough cliques
        ok = possible[candidates].all(axis=1) # drop assemblies with non-possible units
        candidates = candidates[ok]
        keep[keep] = ok
        if candidates.shape[0] == n0 or candidates.shape[0] == 0:
            return candidates, assemblies[~keep]


def _has_partner(assemblies, n_units, chunk=2000):
    """has[i] = True if any assembly j != i shares >= 2 members"""
    m, k = assemblies.shape
    S = scipy.sparse.csr_matrix((np.ones(m * k, np.int32), assemblies.ravel(),
                           np.arange(0, m * k + 1, k)), shape=(m, n_units))
    St = S.T.tocsr()
    has = np.zeros(m, dtype=bool)
    for a in range(0, m, chunk):
        O = (S[a:a + chunk] @ St).tocoo()
        sel = (O.data >= 2) & (O.col != O.row + a) # drop the diagonal
        has[a + O.row[sel]] = True
    return has


def find_cliques(candidates, n_units, size, tri_keys, tol):
    """cliques: candidates + 1 unit whose 3-member subassemblies are in `tri_keys`
    Returns cliques, hits: assembly idx that generated each clique"""
    m = candidates.shape[0]
    flat = candidates.ravel() # flatp[i] belongs to row i // size in candidates
    order = np.argsort(flat, kind="stable")
    inv_rows = order // size # rows that contain unit u: inv_rows[inv_ptr[u]:inv_ptr[u+1]]
    inv_ptr = np.zeros(n_units + 1, dtype=np.int64)
    np.cumsum(np.bincount(flat, minlength=n_units), out=inv_ptr[1:])
    tri_idx = np.array(list(itertools.combinations(range(size + 1),3)), dtype=np.int64)

    out_c, out_h = [], []
    for j in range(m):
        row = candidates[j]
        parts = []
        for u in row:
            l = inv_rows[inv_ptr[u]:inv_ptr[u+1]] # rows containing unit u
            parts.append(l[np.searchsorted(l, j, side="right"):]) # rows after j
        r = np.concatenate(parts)
        if r.size == 0:
            continue
        ids, cnt = np.unique(r, return_counts=True)
        extendable = ids[cnt == size - 1] # candidates sharing exactly size-1 members with 'row'
        if extendable.size == 0:
            continue
        ext_rows = candidates[extendable]
        y = ext_rows[~np.isin(ext_rows, row)] # the one new unit per extendable candidate
        uy, inv, ycnt = np.unique(y, return_inverse=True, return_counts=True)
        keep = ycnt[np.asarray(inv).reshape(-1)] >= 2 # MATLAB's possibleNeurons filter VERIFY
        if not keep.any():
            continue
        extendable = extendable[keep]; y =  y[keep]
        uy = np.unique(y)[::-1] # MATLAB unique-rows order
        combos = np.sort(np.concatenate(
            [np.broadcast_to(row, (uy.size, size)), uy[:, None]], axis=1), axis=1)
        ok = _missing_fraction(combos, tri_keys, n_units, tri_idx) <= tol # fraction of 3-subassemblies in 'triplets'
        for yy, c in zip(uy[ok], combos[ok]):
            out_c.append(c)
            out_h.append(np.concatenate(([j], extendable[y == yy])))
    if not out_c:
        return np.empty((0, size + 1), dtype=np.int64), []
    return np.stack(out_c), out_h


def _missing_fraction(combos, tri_keys, n_units, tri_idx):
    """Fraction of each clique's 3-subsets that are not in `triplets`."""
    if tri_keys.size == 0:
        return np.ones(combos.shape[0])
    N = np.int64(n_units)
    keys = ((combos[:,tri_idx[:, 0]] * N + combos[:,tri_idx[:, 1]]) * N
            + combos[:,tri_idx[:, 2]])
    pos = np.minimum(np.searchsorted(tri_keys, keys), tri_keys.size - 1)
    return (tri_keys[pos] != keys).mean(axis=1)


def rate_cliques(members, times, units, flat, offsets, n_spikes, w, thr, n_min):
    """members: (n, k) sorted unit ids, one candidate per row. Returns bool (n,)."""
    passes = np.empty(members.shape[0], dtype=np.bool_)
    rate_cliques_parallel(times, units, flat, offsets, n_spikes,
                      np.ascontiguousarray(members,dtype=np.int64), w, float(thr), int(n_min), False, passes)
    return passes


@njit(cache=True, parallel=True, error_model="numpy")
def rate_cliques_parallel(times, units, flat, offsets, n_spikes, cand_members,
                      w, thr, n_min, nan_fails, passes):
    """cand_members: (n, k) sorted rows. passes: (n,) bool output."""
    for i in prange(cand_members.shape[0]):
        passes[i] = _rate_one(times, units, flat, offsets, n_spikes,
                                  cand_members[i], w, thr, n_min, nan_fails)


@njit(cache=True, nogil=True, error_model="numpy")
def _rate_one(times, units, flat, offsets, n_spikes, members, w, thr, n_min, nan_fails):
    """Affinity criterion only, for every member  (non-members include j itself). members: sorted, size >= 3."""
    n_units = n_spikes.shape[0]
    n_members = members.shape[0]
    n_others = n_members - 1
    for jp in range(n_members):
        j = members[jp]
        nj = float(n_spikes[j])
        if nj == 0.0:
            return False

        # complete activations of the other members (no zero patch, as in MATLAB)
        stimes, scodes = _stream(flat, offsets, members, jp, -1)
        starts, ends, dur = _profile(stimes, scodes, n_others, w, True)
        counts = _grouped_coverage(times, units, starts, ends, n_units)
        if starts.shape[0] < n_min: # min number of assembly activations
            return False

        count_nonmember = 0.0
        for u in range(n_units):
            count_nonmember += counts[u]
        n_nonmember = float(times.shape[0])
        for t in range(n_members):
            if t != jp:
                count_nonmember -= counts[members[t]]
                n_nonmember -= n_spikes[members[t]]

        z = _z_test(float(counts[j]), nj, count_nonmember, n_nonmember)
        if z < thr or (nan_fails and z != z):      # NaN passes, as in MATLAB
            return False
    return True

# --- low-level helpers ---

def unique_rows_stable(a):
    """Equivalent of MATLAB unique(a, 'rows', 'stable')"""
    if a.shape[0] == 0:
        return a
    _, idx = np.unique(a.astype(np.uint8), axis=0, return_index=True)
    return a[np.sort(idx)]


def unique_rows(a, return_index=False, return_inverse=False):
    """Equivalent of MATLAB unique(a,'rows') for equal-size sorted index rows, in the order MATLAB
    gives for the equivalent logical matrix (= descending tuple order)."""
    res = np.unique(a, axis=0, return_index=True, return_inverse=return_inverse)
    u, idx = res[0][::-1], res[1][::-1]
    if return_inverse:
        inv = np.asarray(res[2]).reshape(-1)
        inv = (u.shape[0] - 1) - inv               # position after reversal
        return (u, idx, inv) if return_index else (u, inv)
    return (u, idx) if return_index else u


def to_bool(members, n_units):
    """Members to boolean representation of assemblies"""
    out = np.zeros((members.shape[0], n_units), dtype=bool)
    out[np.arange(members.shape[0])[:,None], members] = True
    return out


def to_members(assemblies, size):
    """Boolean to members representation of assemblies"""
    return np.nonzero(assemblies)[1].reshape(-1, size).astype(np.int64)


@njit(cache=True, nogil=True)
def _stream(flat_times, offsets, members, skip_a, skip_b):
    """Merged spikes of `members` (sorted ascending) leaving out the member
    at positions skip_a / skip_b (-1 = none). Codes = rank among kept members.
    Stable sort keeps (time, id) order, as sortrows did."""
    total = 0
    for t in range(members.shape[0]):
        if t != skip_a and t != skip_b:
            u = members[t]
            total += offsets[u + 1] - offsets[u]
    tt = np.empty(total)
    cc = np.empty(total, np.int64)
    p = 0
    c = 0
    for t in range(members.shape[0]):
        if t == skip_a or t == skip_b:
            continue
        u = members[t]
        for q in range(offsets[u], offsets[u + 1]):
            tt[p] = flat_times[q]
            cc[p] = c
            p += 1
        c += 1
    order = np.argsort(tt, kind="mergesort") # stable
    return tt[order], cc[order]


@njit(cache=True, nogil=True)
def _profile(st, sc, k, w, patch_zero):
    """Window starts/ends and overlap-corrected duration for the activations
    of k cells. k == 1: windows around the single unit's spikes (the MATLAB
    'pair' branch). patch_zero: apply the ==0 -> NaN patch (incomplete case)."""
    if k == 1:
        starts = st - w / 2
        ends = st + w / 2
    else:
        act = _common_intervals(st, sc, w, k, k - 1, 0)
        m = act.shape[0]
        if m == 0:                       # MEX returns a 1x2 zero matrix
            act = np.zeros((1, 2))
            m = 1
        starts = np.empty(m)
        ends = np.empty(m)
        for r in range(m):
            a = act[r, 0]
            b = act[r, 1]
            if patch_zero and (a == 0.0 or b == 0.0):
                c = np.nan
            else:
                c = (a + b) / 2
            starts[r] = c - w / 2
            ends[r] = c + w / 2
    acc = 0.0
    for r in range(starts.shape[0] - 1):
        d = starts[r + 1] - starts[r]
        if not (d > w):                 # NaN falls through, like MATLAB
            acc += d - w
    return starts, ends, w * starts.shape[0] + acc


@njit(cache=True, nogil=True)
def _common_intervals(times, codes, window, n_cells, anchor, old_end0):
    """times: float64, sorted by (time, id)
       codes: int64, 0-based, in {0, n_cells-1} (NOT bounds-checked)
       anchor: 0-based anchor code"""
    L = times.shape[0]
    n_anchor = 0 # count anchor spikes
    for i in range(L):
        if codes[i] == anchor:
            n_anchor += 1
    out = np.empty((n_anchor, 2)) # at most one interval per anchor spike
    occ = np.full(n_cells, np.nan) # found spike times per cell, NaN: unset (WAS 0!)
    row = 0
    old_end = old_end0 # index of last found spike, old_end0 is used to reproduce MEX bug

    for i in range(L):
        if codes[i] != anchor:
            continue
        occ[:] = np.nan # reset found spikes
        occ[anchor] = times[i]
        counter = 1 # number of cells found for this anchor spike

        # backwards search: nearest occurrence per cell
        j = i - 1
        while j > old_end and (times[i] - times[j]) < window:
            c = codes[j]
            if np.isnan(occ[c]):
                occ[c] = times[j]
                counter += 1
            if counter == n_cells:
                out[row, 0] = times[j]
                out[row, 1] = times[i]
                old_end = i
                row += 1
                break
            j -= 1

        # forwards search: latest occurrence per cell (if not yet complete)
        if counter != n_cells:
            j = i + 1
            while j < L and (times[j] - times[i]) < window and codes[j] != anchor:
                c = codes[j]
                if np.isnan(occ[c]):
                    counter += 1
                occ[c] = times[j] # this could be inside if to keep first occurrence per cell
                if counter == n_cells:
                    cur_min = times[j] # first spike in this window
                    for k in range(n_cells):
                        if occ[k] < cur_min:
                            cur_min = occ[k]
                        if times[j] - occ[k] > window: # drop earliest found spike if this window is too wide
                            counter -= 1
                            occ[k] = np.nan
                    if counter == n_cells:
                        out[row, 0] = cur_min
                        out[row, 1] = times[j]
                        old_end = j
                        row += 1
                        break
                j += 1
    return out[:row]


@njit(cache=True, nogil=True)
def _grouped_coverage(times, units, starts, ends, n_units):
    """Per-unit counts of spikes inside the intervals, each spike counted
    at most once (same semantics as ExclusiveCountInIntervals, summed per
    unit). times sorted; units: 0-based id per spike; closed intervals."""
    counts = np.zeros(n_units, dtype=np.int64)
    n = times.shape[0]
    j = 0
    for i in range(starts.shape[0]):
        s = starts[i]
        e = ends[i]
        if s != s or e != e: # NaN interval: counts nothing
            continue
        if j >= n:
            break
        if times[j] < s: # jump to first x >= s
            j += np.searchsorted(times[j:], s)
        while j < n and times[j] <= e:
            counts[units[j]] += 1
            j += 1
    return counts


@njit(cache=True, nogil=True, error_model="numpy")
def _z_test(s1, n1, s2, n2):
    p1 = s1 / n1
    p2 = s2 / n2
    P = (p1 * n1 + p2 * n2) / (n1 + n2)
    v = P * (1.0 - P) * (1.0 / n1 + 1.0 / n2)
    if v < 0.0:
        return np.nan
    return (p1 - p2) / np.sqrt(v) # 0/0 -> nan, x/0 -> +-inf


@njit(cache=True, nogil=True)
def _count_unit(flat_times, lo, hi, starts, ends):
    """Spikes of one unit (flat_times[lo:hi], sorted) inside the closed
    intervals, each counted once. Same semantics as ExclusiveCountInIntervals."""
    j = lo
    total = 0
    for i in range(starts.shape[0]):
        s = starts[i]
        e = ends[i]
        if s != s or e != e:
            continue
        if j >= hi:
            break
        if flat_times[j] < s:
            j += np.searchsorted(flat_times[j:hi], s)
        while j < hi and flat_times[j] <= e:
            total += 1
            j += 1
    return total