import numpy as np
import itertools
from numba import njit, prange

def skip_duplicate_extensions(l_array0):
    """for each parent assembly, find units whose addition would create the same candidate as an earlier parent"""
    n_units = l_array0.shape[1]
    seen = set()
    skip = []
    for row in l_array0:
        # encode members as logical array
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


def unique_rows_stable(a):
    """equivalent of MATLAB unique(a, 'rows', 'stable')."""
    if a.shape[0] == 0:
        return a
    _, idx = np.unique(a.astype(np.uint8), axis=0, return_index=True)
    return a[np.sort(idx)]


def unique_rows(a, return_index=False, return_inverse=False):
    """unique(a,'rows') for equal-size sorted index rows, in the order MATLAB
    gives for the equivalent logical matrix (= descending tuple order)."""
    res = np.unique(a, axis=0, return_index=True, return_inverse=return_inverse)
    u, idx = res[0][::-1], res[1][::-1]
    if return_inverse:
        inv = np.asarray(res[2]).reshape(-1)
        inv = (u.shape[0] - 1) - inv               # position after reversal
        return (u, idx, inv) if return_index else (u, inv)
    return (u, idx) if return_index else u


def to_bool(members, n_units):
    out = np.zeros((members.shape[0], n_units), dtype=bool)
    out[np.arange(members.shape[0])[:,None], members] = True
    return out

# --- extension ---

def extend_assemblies(mem, skip, t, u, flat, offsets, n_spikes, w, thr, n_min, chunk):
    """thr = (thr0, thr1). Returns parent_ids, unit_ids with z >= thr1."""
    n_units = len(n_spikes); n_prev = mem.shape[0]
    mem = np.ascontiguousarray(mem, dtype=np.int64)
    parents = []; units_out = []
    for a in range(0, n_prev, chunk):
        b = min(a + chunk, n_prev)
        lens = np.fromiter((len(skip[i]) for i in range(a, b)), np.int64, b - a)
        ptr = np.zeros(b - a + 1, dtype=np.int64)
        np.cumsum(lens, out=ptr[1:])
        idx = np.concatenate([skip[i] for i in range(a, b)]).astype(np.int64)
        z = np.empty((b - a, n_units))
        extend_parallel(t, u, flat, offsets, n_spikes, mem[a:b], ptr, idx, w, float(thr[0]), n_min, z)
        with np.errstate(invalid="ignore"):
            r, c = np.nonzero(z >= thr[1])
        parents.append(r + a)
        units_out.append(c)
    parents = np.concatenate(parents)
    units_out = np.concatenate(units_out)
    order = np.lexsort((parents, units_out)) # reproduce MATLAB's column-major order
    return parents[order], units_out[order]


@njit(cache=True, parallel=True, error_model="numpy")
def extend_parallel(times, units, flat_times, offsets, n_spikes, members_2d,
                 skip_ptr, skip_idx, w, thr0, n_min, z_out):
    """members_2d: (n, k) sorted rows. z_out: (n, n_units) float64."""
    """
    times: all spike times, sorted. units: 0-based unit id per spike.
    n_spikes: n spikes per unit. members, skip: 0-based unit indices.
    Returns z (n_units,), NaN where not tested or criterion 1 failed.
    """
    for i in prange(members_2d.shape[0]):
        _extend_one(times, units, flat_times, offsets, n_spikes,
                      members_2d[i], skip_idx[skip_ptr[i]:skip_ptr[i + 1]],
                      w, thr0, n_min, z_out[i])


@njit(cache=True, nogil=True, error_model="numpy")
def _extend_one(times, units, flat_times, offsets, n_spikes, members,
                  skip, w, thr0, n_min, out):
    n_units = n_spikes.shape[0]
    n_members = members.shape[0]
    out[:] = np.nan

    # assembly activations
    stimes, scodes = _stream(flat_times, offsets, members, -1, -1)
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
        stimes_inc, scodes_inc = _stream(flat_times, offsets, members, without, -1)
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

def confirm_assemblies(members, assembly_id, neuron_id, t, u, flat_t, offsets, n_spikes, w, thr):
    cand = np.concatenate([members[assembly_id], neuron_id[:,None]], axis=1) # rows: assemblies to confirm
    passes = np.empty(cand.shape[0], dtype=np.bool_)
    confirm_parallel(t, u, flat_t, offsets, n_spikes, np.ascontiguousarray(cand, dtype=np.int64),
                 neuron_id.astype(np.int64), w, float(thr[0]), float(thr[1]), False, passes)
    return passes


@njit(cache=True, parallel=True, error_model="numpy")
def confirm_parallel(times, units, flat_times, offsets, n_spikes, cand_members,
                 new_units, w, thr0, thr1, nan_fails, passes):
    """cand_members: (n, k+1) sorted rows. new_units: (n,) unit ids.
    passes: (n,) bool output."""
    for i in prange(cand_members.shape[0]):
        passes[i] = _confirm_one(times, units, flat_times, offsets, n_spikes,
                                 cand_members[i], new_units[i], w,
                                 thr0, thr1, nan_fails)

@njit(cache=True, nogil=True, error_model="numpy")
def _confirm_one(times, units, flat_times, offsets, n_spikes, members,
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
        st, sc = _stream(flat_times, offsets, members, jp, -1)
        starts, ends, dur = _profile(st, sc, n_others, w, False)
        counts = _grouped_coverage(times, units, starts, ends, n_units)

        g = 0.0
        for u in range(n_units):
            g += counts[u]
        n_non = float(times.shape[0])
        for t in range(n_members):
            if t != jp:
                g -= counts[members[t]]
                n_non -= n_spikes[members[t]]
        count = float(counts[j])
        nj = float(n_spikes[j])

        # criterion 1 (non-members include j itself, as in MATLAB)
        z1 = _z_test(count, nj, g, n_non)
        if z1 < thr0 or (nan_fails and z1 != z1):
            return False

        # criterion 2: remove one more member at a time
        for wo in range(n_others):
            pos = wo if wo < jp else wo + 1        # position in `members`
            st2, sc2 = _stream(flat_times, offsets, members, jp, pos)
            s2, e2, d2 = _profile(st2, sc2, n_others - 1, w, True)
            c = _count_unit(flat_times, offsets[j], offsets[j + 1], s2, e2)
            c_inc = c / d2 * dur
            z2 = _z_test(count, nj, c_inc, nj)
            if z2 < thr1 or (nan_fails and z2 != z2):
                return False
    return True

# --- defragmentation ---

def prune(assemblies, n_units, cs, relaxed):
    """Repeat the two 'non-extendable' removals until nothing changes.
    Returns (candidates, list of removed blocks in MATLAB's append order)."""
    cand, nonext = assemblies, []
    while True:
        n0 = cand.shape[0]
        if n0 > 1:                                    # MATLAB: NaN max for a lone row
            drop = ~_has_partner(cand, n_units)
            nonext.append(cand[drop])
            cand = cand[~drop]
        cnt = np.bincount(cand.ravel(), minlength=n_units)
        possible = cnt >= cs - int(relaxed)
        bad = ~possible[cand].all(axis=1)
        nonext.append(cand[bad])
        cand = cand[~bad]
        if cand.shape[0] == n0 or cand.shape[0] == 0:
            return cand, nonext


def find_cliques(cand, n_units, cs, tri_keys, tol):
    """Port of the `for j` loop. Returns (combos (n, cs+1), hits list)."""
    m = cand.shape[0]
    flat = cand.ravel()
    order = np.argsort(flat, kind="stable")
    inv_rows = order // cs                             # rows per unit, ascending
    inv_ptr = np.zeros(n_units + 1, dtype=np.int64)
    np.cumsum(np.bincount(flat, minlength=n_units), out=inv_ptr[1:])
    tri_idx = np.array(list(itertools.combinations(range(cs + 1), 3)),
                       dtype=np.int64)

    out_c, out_h = [], []
    for j in range(m):
        row = cand[j]
        parts = []
        for u in row:
            l = inv_rows[inv_ptr[u]:inv_ptr[u + 1]]
            parts.append(l[np.searchsorted(l, j, side="right"):])   # rows after j
        r = np.concatenate(parts)
        if r.size == 0:
            continue
        ids, cnt = np.unique(r, return_counts=True)
        ext = ids[cnt == cs - 1]                       # share exactly cs-1 members
        if ext.size == 0:
            continue
        ext_rows = cand[ext]
        y = ext_rows[~np.isin(ext_rows, row)]          # the one new unit per ext
        uy, inv, ycnt = np.unique(y, return_inverse=True, return_counts=True)
        keep = ycnt[np.asarray(inv).reshape(-1)] >= 2  # MATLAB's possibleNeurons filter
        if not keep.any():
            continue
        ext, y = ext[keep], y[keep]
        uy = np.unique(y)[::-1]                        # MATLAB unique-rows order
        combos = np.sort(np.concatenate(
            [np.broadcast_to(row, (uy.size, cs)), uy[:, None]], axis=1), axis=1)
        ok = _missing_fraction(combos, tri_keys, n_units, tri_idx) <= tol
        for yy, c in zip(uy[ok], combos[ok]):
            out_c.append(c)
            out_h.append(np.concatenate(([j], ext[y == yy])))
    if not out_c:
        return np.empty((0, cs + 1), dtype=np.int64), []
    return np.stack(out_c), out_h


def rate_ssa_assemblies(members, t, u, flat_t, offsets, n_spikes, w, thr, n_min):
    """members: (n, k) sorted unit ids, one candidate per row. Returns bool (n,)."""
    passes = np.empty(members.shape[0], dtype=np.bool_)
    rate_ssa_parallel(t, u, flat_t, offsets, n_spikes,
                      np.ascontiguousarray(members, dtype=np.int64),
                      w, float(thr), int(n_min), False, passes)
    return passes


@njit(cache=True, parallel=True, error_model="numpy")
def rate_ssa_parallel(times, units, flat_times, offsets, n_spikes, cand_members,
                      w, thr, n_min, nan_fails, passes):
    """cand_members: (n, k) sorted rows. passes: (n,) bool output."""
    for i in prange(cand_members.shape[0]):
        passes[i] = _rate_ssa_one(times, units, flat_times, offsets, n_spikes,
                                  cand_members[i], w, thr, n_min, nan_fails)


@njit(cache=True, nogil=True, error_model="numpy")
def _rate_ssa_one(times, units, flat_times, offsets, n_spikes, members,
                  w, thr, n_min, nan_fails):
    """Affinity criterion only, for every member. members: sorted, size >= 3."""
    n_units = n_spikes.shape[0]
    n_members = members.shape[0]
    n_others = n_members - 1
    for jp in range(n_members):
        j = members[jp]
        nj = float(n_spikes[j])
        if nj == 0.0:
            return False

        # complete activations of the other members (no zero patch, as in MATLAB)
        st, sc = _stream(flat_times, offsets, members, jp, -1)
        starts, ends, dur = _profile(st, sc, n_others, w, True)
        counts = _grouped_coverage(times, units, starts, ends, n_units)
        if starts.shape[0] < n_min: # min number of assembly activations
            return False

        g = 0.0
        for q in range(n_units):
            g += counts[q]
        n_non = float(times.shape[0])
        for t in range(n_members):
            if t != jp:
                g -= counts[members[t]]            # non-members include j itself
                n_non -= n_spikes[members[t]]

        z = _z_test(float(counts[j]), nj, g, n_non)
        if z < thr or (nan_fails and z != z):      # NaN passes, as in MATLAB
            return False
    return True

# --- low-level helpers ---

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