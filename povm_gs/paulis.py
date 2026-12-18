"""Pauli-string algebra, operator pools and translation orbits.

Representation
--------------
* A Pauli string on L qubits is a str over {'I','X','Y','Z'}.
* Internally strings are bit-packed into (x, z) uint64 words (symplectic
  representation, Y = i X Z); products and phases are computed with XOR and
  popcounts, which makes building the O(M^2) product table of an operator pool
  fast even for L = 128.
* After de-duplication every distinct operator gets an integer id.  Ids are
  sorted by weight (identity = id 0) so that all operators of a given weight
  form a contiguous block ``offsets[w, 0]:offsets[w, 1]``.  An operator id is
  described by ``sites_padded[id, :w]`` (sites) and ``axes_padded[id, :w]``
  (0=X, 1=Y, 2=Z).

Pools and templates (manuscript Sec. IV B 2)
--------------------------------------------
``build_pauli_pool(L, w, R)`` returns all Pauli strings of weight <= w whose
non-identity sites span at most R bonds on the ring.  For w = 2 the
translation orbits ("templates") are the 3 single-site Paulis and the 9 R
two-site Paulis at separations 1..R, i.e. 3 + 9R templates (at L = 2R the two
orientations of the separation-L/2 orbit coincide and there are fewer).
"""

from __future__ import annotations

import math
from itertools import combinations, product
from typing import Optional

import numpy as np
import torch

# ----------------------------------------------------------------- bit packing

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount_u64(arr_u64: np.ndarray) -> np.ndarray:
    """
    Supports arr_u64 shape (...,) or (..., nwords) of uint64.
    Returns popcount summed across words -> shape arr_u64.shape[:-1] if 2D.
    """
    arr_u64 = np.ascontiguousarray(arr_u64, dtype=np.uint64)

    if arr_u64.ndim == 1:
        b = arr_u64.view(np.uint8).reshape(arr_u64.shape + (8,))
        return _POP8[b].sum(axis=-1, dtype=np.uint16)

    # arr_u64.ndim == 2 (or more): popcount per word then sum across words
    b = arr_u64.view(np.uint8).reshape(arr_u64.shape + (8,))          # (..., nwords, 8)
    pc_per_word = _POP8[b].sum(axis=-1, dtype=np.uint16)             # (..., nwords)
    return pc_per_word.sum(axis=-1, dtype=np.uint16)                 # (...)


def pauli_strings_to_xz_u64(strings: list[str]) -> tuple[np.ndarray, np.ndarray]:
    N = len(strings)
    if N == 0:
        return np.empty((0,), dtype=np.uint64), np.empty((0,), dtype=np.uint64)

    nq = len(strings[0])
    if any(len(s) != nq for s in strings):
        raise ValueError("All Pauli strings must have the same length")

    b = ("".join(strings)).encode("ascii")
    u8 = np.frombuffer(b, dtype=np.uint8).reshape(N, nq)

    x_lut = np.zeros(256, dtype=np.uint8)
    z_lut = np.zeros(256, dtype=np.uint8)
    x_lut[ord("X")] = 1
    z_lut[ord("Z")] = 1
    x_lut[ord("Y")] = 1
    z_lut[ord("Y")] = 1
    # 'I' -> 0,0

    x_bits = x_lut[u8]  # (N,64)
    z_bits = z_lut[u8]

    x_bytes = np.packbits(x_bits, axis=1, bitorder="little")  # (N,8)
    z_bytes = np.packbits(z_bits, axis=1, bitorder="little")  # (N,8)

    # Number of uint64 words needed
    nbytes = x_bytes.shape[1]
    nwords = math.ceil(nbytes / 8)

    # Pad to multiple of 8 bytes so we can view as uint64
    pad_bytes = nwords * 8 - nbytes
    if pad_bytes > 0:
        x_bytes = np.pad(x_bytes, ((0, 0), (0, pad_bytes)), mode="constant")
        z_bytes = np.pad(z_bytes, ((0, 0), (0, pad_bytes)), mode="constant")

    # View as uint64
    x = x_bytes.view("<u8").reshape(N, nwords)
    z = z_bytes.view("<u8").reshape(N, nwords)

    return x, z


def xz_u64_to_int8_tensor(x_u: np.ndarray, z_u: np.ndarray, nq: int) -> torch.Tensor:
    """
    x_u, z_u: (U, nwords) uint64 packed little-endian bits.
    Returns: (U, nq) int8 with I=-1,X=0,Y=1,Z=2
    """
    x_u = np.ascontiguousarray(x_u, dtype=np.uint64)
    z_u = np.ascontiguousarray(z_u, dtype=np.uint64)

    if x_u.ndim == 1:
        x_u = x_u[:, None]
        z_u = z_u[:, None]

    U, nwords = x_u.shape

    xb = x_u.view(np.uint8).reshape(U, nwords * 8)
    zb = z_u.view(np.uint8).reshape(U, nwords * 8)

    x_bits = np.unpackbits(xb, axis=1, bitorder="little")[:, :nq]
    z_bits = np.unpackbits(zb, axis=1, bitorder="little")[:, :nq]

    out = np.full((U, nq), -1, dtype=np.int8)
    out[(x_bits == 1) & (z_bits == 0)] = 0
    out[(x_bits == 1) & (z_bits == 1)] = 1
    out[(x_bits == 0) & (z_bits == 1)] = 2
    return torch.from_numpy(out)


def make_identity_first_permutation(uniq_keys_sorted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    U = len(uniq_keys_sorted)

    x0 = uniq_keys_sorted["x"]
    z0 = uniq_keys_sorted["z"]

    # Works for scalar fields or array fields
    if x0.ndim == 1:
        identity_mask = (x0 == 0) & (z0 == 0)
    else:
        identity_mask = np.all(x0 == 0, axis=1) & np.all(z0 == 0, axis=1)

    id_pos = np.nonzero(identity_mask)[0][0]

    order = np.arange(U, dtype=np.int32)
    if id_pos != 0:
        order = np.concatenate(([id_pos], order[:id_pos], order[id_pos+1:])).astype(np.int32)

    inv_order = np.empty(U, dtype=np.int32)
    inv_order[order] = np.arange(U, dtype=np.int32)
    return order, inv_order


def lookup_indices_in_unique(
    x_q: np.ndarray,
    z_q: np.ndarray,
    uniq_keys_sorted: np.ndarray,
    inv_order: np.ndarray,
) -> np.ndarray:
    x_q = np.ascontiguousarray(x_q, dtype=np.uint64)
    z_q = np.ascontiguousarray(z_q, dtype=np.uint64)

    # Ensure 2D (M, nwords) to match dtype fields
    if x_q.ndim == 1:
        x_q = x_q[:, None]
        z_q = z_q[:, None]

    keys_q = np.empty(x_q.shape[0], dtype=uniq_keys_sorted.dtype)
    keys_q["x"] = x_q
    keys_q["z"] = z_q

    pos = np.searchsorted(uniq_keys_sorted, keys_q)
    ok = (pos < len(uniq_keys_sorted)) & (uniq_keys_sorted[pos] == keys_q)
    if not np.all(ok):
        bad = np.nonzero(~ok)[0][:10]
        raise KeyError(f"Some query Paulis not found in unique set. Example indices: {bad.tolist()}")
    return inv_order[pos].astype(np.int32)


def precompute_sites_axes_groups(pauli_sq_list: torch.Tensor):
    """
    pauli_sq_list: (num_ops, nq) int8 with I=-1,X=0,Y=1,Z=2
    Returns padded sites/axes and groups by weight.
    Assumes max_weight <= 4 (works for any, but optimized for small).
    """
    device = pauli_sq_list.device
    num_ops, nq = pauli_sq_list.shape

    nonid = (pauli_sq_list >= 0)
    weights = nonid.sum(dim=1).to(torch.int8)
    max_w = int(weights.max().item())

    sites_padded = torch.full((num_ops, max_w), -1, dtype=torch.int16, device=device)
    axes_padded  = torch.zeros((num_ops, max_w), dtype=torch.int8, device=device)

    groups = []
    for w in range(max_w + 1):
        idx = torch.nonzero(weights == w, as_tuple=False).squeeze(1)
        groups.append(idx)
        if w == 0 or idx.numel() == 0:
            continue

        # Find sites of non-identity; reshape to (count,w)
        # nonzero gives (count*w,2) -> (row_in_idx, site)
        nz = nonid[idx].nonzero(as_tuple=False)
        sites = nz[:, 1].view(idx.numel(), w)  # (count,w)

        axes = pauli_sq_list[idx].gather(1, sites.to(torch.long)).to(torch.int8)

        sites_padded[idx, :w] = sites.to(torch.int16)
        axes_padded[idx, :w]  = axes

    return sites_padded, axes_padded, weights, groups


def sort_ops_by_weight_sites_axes(
    sites_padded: torch.Tensor,  # (U,max_w) int16
    axes_padded: torch.Tensor,   # (U,max_w) int8
    weights: torch.Tensor,       # (U,) int8
):
    # Move to CPU numpy for lexsort
    w = weights.cpu().numpy().astype(np.int16)
    s = sites_padded.cpu().numpy().astype(np.int16)
    a = axes_padded.cpu().numpy().astype(np.int16)

    # Primary: weight; then sites cols; then axes cols
    # np.lexsort uses last key as primary, so reverse order of secondary keys.
    keys = []
    # axes last in priority (so it comes first in lexsort list)
    for col in a.T[::-1]:
        keys.append(col)
    for col in s.T[::-1]:
        keys.append(col)
    keys.append(w)

    perm = np.lexsort(tuple(keys))  # (U,)
    perm_t = torch.from_numpy(perm).long()

    # Ensure identity stays at index 0 (it should, but enforce)
    if perm_t[0].item() != 0:
        # Find where old index 0 ended up and swap
        pos0 = int((perm_t == 0).nonzero(as_tuple=False)[0].item())
        perm_t[0], perm_t[pos0] = perm_t[pos0].clone(), perm_t[0].clone()

    inv_perm = torch.empty_like(perm_t)
    inv_perm[perm_t] = torch.arange(perm_t.numel(), dtype=torch.long)
    return perm_t, inv_perm


# --------------------------------------------------------------- operator pools

def build_pauli_pool(
    n_qubits: int,
    max_weight: int,
    max_range: int,
    h_terms: list[tuple[float, str]] | None = None,
    h_terms_only: bool = True,
    w3_range: int | None = None,
):
    """
    Build a Pauli operator pool over n_qubits.

    Strings of weight >= 3 are restricted to ring span <= w3_range (default
    max_range); w3_range = 2 keeps only contiguous triples.

    If h_terms_only=False:
      - include all Paulis with Hamming weight <= max_weight
      - restrict by ring span <= max_range

    If h_terms_only=True:
      - include identity
      - include all weight-1 X/Y/Z operators
      - include Pauli strings appearing in h_terms

    h_terms format examples:
      (coeff, "XXIIIIIIIII")
    """

    def ring_span(subset, n):
        if len(subset) <= 1:
            return 0
        subset = sorted(subset)
        gaps = [subset[i + 1] - subset[i] for i in range(len(subset) - 1)]
        gaps.append((subset[0] + n) - subset[-1])
        return n - max(gaps)

    pauli_set = set()
    pauli_set.add("I" * n_qubits)

    sites = list(range(n_qubits))
    nonid_ops = ["X", "Y", "Z"]

    # Always include all weight-1 Paulis.
    for i in sites:
        for op in nonid_ops:
            chars = ["I"] * n_qubits
            chars[i] = op
            pauli_set.add("".join(chars))

    # Include Hamiltonian terms if provided.
    if h_terms is not None:
        for term in h_terms:
            if len(term) != 2:
                raise ValueError(f"h_terms entries must be (coeff, pauli_string). Got {term}")
            _coeff, term_str = term
            pauli_set.add(term_str)

    # If requested, stop here.
    if h_terms_only:
        return sorted(pauli_set)

    # Otherwise build full pool up to max_weight/max_range.
    for w in range(1, max_weight + 1):
        span_max = max_range if (w < 3 or w3_range is None) else w3_range
        for subset in combinations(sites, w):
            if ring_span(subset, n_qubits) > span_max:
                continue
            for ops in product(nonid_ops, repeat=w):
                chars = ["I"] * n_qubits
                for pos, op in zip(subset, ops):
                    chars[pos] = op
                pauli_set.add("".join(chars))

    return sorted(pauli_set)


def build_product_tables(
    n_qubits: int,
    pauli_strings: list[str],
    ham_terms: list[tuple[float, str]],
):
    """Product table of an operator pool, and the Hamiltonian / correlator look-ups.

    For a pool {P_1..P_M} every product P_n P_m = phase_nm * Q_{id_nm} is reduced
    to a canonical Pauli string Q.  The distinct Q's (identity first, then
    sorted by weight) are the operators whose expectation values the training
    needs: <P_n P_m> = phase_nm <Q_{id_nm}> fills the Gram matrix (Eq. 32).

    Returns (all torch tensors, CPU):
      pauli_sq_map (M, M) int32  : id_nm
      pauli_sq_ph  (M, M) c64    : phase_nm in {1, i, -1, -i}
      h_ind, h_val (T,)          : ids and coefficients of the Hamiltonian terms
      xx_ind, yy_ind, zz_ind (L, L) int32 : ids of X_i X_j, Y_i Y_j, Z_i Z_j (identity on the diagonal)
      hsq_ind, hsq_val           : ids and coefficients of H^2 (for the energy variance)
      sites_padded (U, w_max) int16, axes_padded (U, w_max) int8 : support and axes of every id
      offsets (w_max+1, 2)       : ids of weight w are offsets[w,0]:offsets[w,1]
    Every product of two pool elements and every Hamiltonian term must lie in the
    table; this holds because the pool always contains the Hamiltonian terms.
    """
    N = len(pauli_strings)
    if N == 0:
        raise ValueError("pauli_strings is empty")
    nq = n_qubits

    # ---- 1) Base Paulis -> packed ----
    x, z = pauli_strings_to_xz_u64(pauli_strings)
    nwords = x.shape[1]  # number of uint64 words per operator

    # ---- 2) All unique products from P_n P_m over upper triangle ----
    iu, ju = np.triu_indices(N)
    xi, zi = x[iu], z[iu]
    xj, zj = x[ju], z[ju]

    xp = xi ^ xj
    zp = zi ^ zj

    # --- FIXED PHASE: canonical Pauli convention Y = i X Z ---
    # e = s1 + s2 - s3 + 2*c  (mod 4), phase = i^e
    s1 = popcount_u64(xi & zi).astype(np.int16)   # x_i · z_i  (# of Y's in left)
    s2 = popcount_u64(xj & zj).astype(np.int16)   # x_j · z_j  (# of Y's in right)
    s3 = popcount_u64(xp & zp).astype(np.int16)   # x_p · z_p  (# of Y's in product)
    c  = popcount_u64(zi & xj).astype(np.int16)   # Z-X crossing term

    k = ((s1 + s2 - s3 + 2*c) & 3).astype(np.uint8)  # 0..3

    keys = np.empty(xp.shape[0], dtype=[("x", np.uint64, (nwords,)), ("z", np.uint64, (nwords,))])
    keys["x"] = xp
    keys["z"] = zp

    uniq_keys_sorted, inv_upper_sorted = np.unique(keys, return_inverse=True)

    # identity-first ordering (keeps uniq_keys_sorted sorted for searchsorted)
    order, inv_order = make_identity_first_permutation(uniq_keys_sorted)

    # Build unique_tensor in identity-first order (CPU)
    uniq_x = uniq_keys_sorted["x"][order]
    uniq_z = uniq_keys_sorted["z"][order]
    unique_tensor = xz_u64_to_int8_tensor(uniq_x, uniq_z, nq)

    # Map upper-tri indices from sorted-unique -> identity-first unique
    inv_upper = inv_order[inv_upper_sorted].astype(np.int32)

    # ---- 3) pauli_sq_map and pauli_sq_ph ----
    pauli_sq_map_np = np.empty((N, N), dtype=np.int32)
    pauli_sq_map_np[iu, ju] = inv_upper
    pauli_sq_map_np[ju, iu] = pauli_sq_map_np[iu, ju]

    phase_lut = np.array([1+0j, 1j, -1+0j, -1j], dtype=np.complex64)  # i^k
    ph_upper = phase_lut[k]

    pauli_sq_ph_np = np.empty((N, N), dtype=np.complex64)
    pauli_sq_ph_np[iu, ju] = ph_upper
    pauli_sq_ph_np[ju, iu] = np.conj(ph_upper)

    pauli_sq_map = torch.from_numpy(pauli_sq_map_np)
    pauli_sq_ph = torch.from_numpy(pauli_sq_ph_np)

    # Sanity: identity at 0
    assert torch.all(unique_tensor[0] == -1)
    diag_idx = pauli_sq_map.diagonal()
    assert torch.all(diag_idx == 0)
    assert torch.all(pauli_sq_ph.diagonal() == 1)


    # ---- 4) Hamiltonian terms -> indices in unique_tensor ----
    T = len(ham_terms)
    h_val_np = np.array([c for c, _ in ham_terms], dtype=np.float32)
    h_strs = [s for _, s in ham_terms]
    hx, hz = pauli_strings_to_xz_u64(h_strs)

    h_ind_np = lookup_indices_in_unique(hx, hz, uniq_keys_sorted, inv_order)
    h_ind = torch.from_numpy(h_ind_np)
    h_val = torch.from_numpy(h_val_np)

    # ---- 5) Build H^2 coefficients aggregated over unique terms ----
    if T == 0:
        hsq_ind = torch.empty((0,), dtype=torch.int32)
        hsq_val = torch.empty((0,), dtype=torch.float32)
    else:
        hiu, hju = np.triu_indices(T)
        c_i = h_val_np[hiu]
        c_j = h_val_np[hju]

        x_i, z_i = hx[hiu], hz[hiu]
        x_j, z_j = hx[hju], hz[hju]

        hxp = x_i ^ x_j
        hzp = z_i ^ z_j

        # --- FIXED PHASE for H^2 products (same canonical convention) ---
        hs1 = popcount_u64(x_i & z_i).astype(np.int16)
        hs2 = popcount_u64(x_j & z_j).astype(np.int16)
        hs3 = popcount_u64(hxp & hzp).astype(np.int16)
        hc  = popcount_u64(z_i & x_j).astype(np.int16)

        hk = ((hs1 + hs2 - hs3 + 2*hc) & 3).astype(np.uint8)

        re_factor = np.zeros_like(hk, dtype=np.float32)
        re_factor[hk == 0] = 1.0
        re_factor[hk == 2] = -1.0

        contrib = c_i * c_j * re_factor
        off = (hiu != hju)
        contrib[off] *= 2.0

        hprod_idx = lookup_indices_in_unique(hxp, hzp, uniq_keys_sorted, inv_order)

        U = unique_tensor.shape[0]
        acc = np.bincount(hprod_idx, weights=contrib.astype(np.float64), minlength=U).astype(np.float32)

        nz = np.nonzero(acc != 0.0)[0]
        hsq_ind = torch.from_numpy(nz.astype(np.int32))
        hsq_val = torch.from_numpy(acc[nz])

    # ---- 6) xx_ind, yy_ind, zz_ind ----
    # Build mask for pairs (i,j) in packed (nq*nq, nwords) form.
    word = (np.arange(nq, dtype=np.int64) // 64).astype(np.int64)         # (nq,)
    bit = (np.uint64(1) << (np.arange(nq, dtype=np.uint64) % np.uint64(64))).astype(np.uint64)

    mask_words = np.zeros((nq, nq, nwords), dtype=np.uint64)              # (nq,nq,nwords)

    # Fill per-word (nwords is small), vectorized over i,j
    for w in range(nwords):
        left  = np.where(word[:, None] == w, bit[:, None], np.uint64(0))  # (nq,nq)
        right = np.where(word[None, :] == w, bit[None, :], np.uint64(0))  # (nq,nq)
        mask_words[:, :, w] = left | right

    mask_flat = mask_words.reshape(nq * nq, nwords)

    zeros_flat = np.zeros_like(mask_flat)

    # X_i X_j: x=mask, z=0
    xx_idx = lookup_indices_in_unique(mask_flat, zeros_flat, uniq_keys_sorted, inv_order).reshape(nq, nq)

    # Y_i Y_j: x=mask, z=mask
    yy_idx = lookup_indices_in_unique(mask_flat, mask_flat, uniq_keys_sorted, inv_order).reshape(nq, nq)

    # Z_i Z_j: x=0, z=mask
    zz_idx = lookup_indices_in_unique(zeros_flat, mask_flat, uniq_keys_sorted, inv_order).reshape(nq, nq)

    xx_ind = torch.from_numpy(xx_idx.astype(np.int32))
    yy_ind = torch.from_numpy(yy_idx.astype(np.int32))
    zz_ind = torch.from_numpy(zz_idx.astype(np.int32))

    # ---- 7) Compress unique_tensor into sites/axes/weights/groups ----
    sites_padded, axes_padded, weights, groups = precompute_sites_axes_groups(unique_tensor)

    # ---- 8) SORT operators by weight/sites/axes for fast evaluation ----
    perm, inv_perm = sort_ops_by_weight_sites_axes(sites_padded, axes_padded, weights)

    # Apply permutation to compressed representation
    sites_padded = sites_padded[perm]
    axes_padded  = axes_padded[perm]
    weights      = weights[perm]

    # Remap ALL indices into the sorted indexing
    # (Use long for indexing then cast back to int32)
    invp = inv_perm.to(torch.long)

    pauli_sq_map = invp[pauli_sq_map.to(torch.long)].to(torch.int32)
    h_ind        = invp[h_ind.to(torch.long)].to(torch.int32)
    hsq_ind      = invp[hsq_ind.to(torch.long)].to(torch.int32)
    xx_ind       = invp[xx_ind.to(torch.long)].to(torch.int32)
    yy_ind       = invp[yy_ind.to(torch.long)].to(torch.int32)
    zz_ind       = invp[zz_ind.to(torch.long)].to(torch.int32)

    # Rebuild groups after sorting (now contiguous-ish but this is fine)
    max_w = int(weights.max().item())
    counts = torch.bincount(weights.to(torch.int64), minlength=max_w + 1)  # (max_w+1,)
    starts = torch.zeros_like(counts)
    starts[1:] = torch.cumsum(counts, dim=0)[:-1]
    ends = starts + counts

    offsets = torch.stack([starts, ends], dim=1)  # shape (max_w+1, 2)

    # Sanity: identity still at 0 after sorting
    assert (weights[0].item() == 0), "Identity should remain first after sorting."
    diag_idx = pauli_sq_map.diagonal()
    assert torch.all(diag_idx == 0)
    assert torch.all(pauli_sq_ph.diagonal() == 1)
            
    
    
    
    # sort h_ind and hsq_ind so that we can quickly compute relevant values of h_ind and hsq_ind when computing the operators. 
    #h_ind, sort_ind = torch.sort(h_ind)
    #h_val = h_val[sort_ind]
    #hsq_ind, sort_ind = torch.sort(hsq_ind)
    #hsq_val = hsq_val[sort_ind]

    return (
        pauli_sq_map, pauli_sq_ph,
        h_ind, h_val,
        xx_ind, yy_ind, zz_ind,
        hsq_ind, hsq_val,
        sites_padded, axes_padded, offsets
    )


# ------------------------------------------------------------ translation orbits

def _parse_weight2_pauli(s: str):
    """Return (i, j, op_i, op_j) for a weight-2 Pauli string; raises if not weight-2."""
    sites = [t for t, c in enumerate(s) if c != 'I']
    if len(sites) != 2:
        raise ValueError("Not weight-2")
    i, j = sites
    return i, j, s[i], s[j]


def _parse_weight1_pauli(s: str):
    """Return (i, op_i) for a weight-1 Pauli string; raises if not weight-1."""
    sites = [t for t, c in enumerate(s) if c != 'I']
    if len(sites) != 1:
        raise ValueError("Not weight-1")
    i = sites[0]
    return i, s[i]


def build_momentum_groups_weight2(
    pauli_pool: list[str],
    n_qubits: int,
    *,
    max_weight: int = 2,                     # NEW
    include_displacements: str = "all",
    canonicalize_half_turn: bool = True,
):
    """Group Pauli strings into translation orbits (weight ≤ max_weight).

    Weight-1 groups: key = (oi, 'I', 1)
    Weight-2 groups: key = (oi, oj, disp)

    Returns:
        groups: list[dict] with keys:
            - key: tuple
            - idxs: LongTensor of indices into pauli_pool
            - origins: LongTensor of origin sites i for each idx
    """
    assert max_weight in (1, 2, 3), "max_weight must be 1, 2 or 3"

    L = n_qubits
    buckets: dict[tuple, list[tuple[int, int]]] = {}

    # -------------------------
    # weight-1 Paulis (always)
    # -------------------------
    for idx, s in enumerate(pauli_pool):
        try:
            i, oi = _parse_weight1_pauli(s)
        except ValueError:
            continue

        key = (oi, "I", 1)
        buckets.setdefault(key, []).append((idx, i))

    # -------------------------
    # weight-2 Paulis (optional)
    # -------------------------
    if max_weight >= 2:
        for idx, s in enumerate(pauli_pool):
            try:
                i, j, oi, oj = _parse_weight2_pauli(s)
            except ValueError:
                continue

            disp = (j - i) % L

            # canonicalize direction (shortest arc)
            if disp > (L // 2):
                i, j = j, i
                oi, oj = oj, oi
                disp = (j - i) % L

            if include_displacements == "nonzero" and disp == 0:
                continue

            # special L/2 handling
            if canonicalize_half_turn and (L % 2 == 0) and (disp == L // 2):
                if (oj, oi) < (oi, oj):
                    oi, oj = oj, oi
                    i = j  # keep origin consistent

            key = (oi, oj, disp)
            buckets.setdefault(key, []).append((idx, i))

    # -------------------------
    # weight-3 Paulis
    # -------------------------
    # Origin = first site after the largest gap on the ring, so that the string
    # reads (0, d1, d2) with d1 < d2 <= span < L/2; key = (('w3', op_0, op_1, op_2), d1, d2).
    if max_weight >= 3:
        for idx, s in enumerate(pauli_pool):
            st = [t for t, c in enumerate(s) if c != 'I']
            if len(st) != 3:
                continue
            gaps = [(st[(q + 1) % 3] - st[q]) % L for q in range(3)]
            q0 = (max(range(3), key=lambda q: gaps[q]) + 1) % 3
            o = st[q0]
            rel = sorted(((t - o) % L, s[t]) for t in st)
            if rel[-1][0] * 2 >= L:
                raise ValueError(f"weight-3 template {s} spans >= L/2; translation orbit ambiguous")
            key = (("w3",) + tuple(op for _, op in rel), rel[1][0], rel[2][0])
            buckets.setdefault(key, []).append((idx, o))

    # -------------------------
    # finalize groups
    # -------------------------
    groups = []
    for key, pairs in sorted(buckets.items(), key=lambda kv: (0, kv[0], "") if not isinstance(kv[0][0], tuple) else (1, (), str(kv[0]))):
        idxs = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        origins = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        groups.append({"key": key, "idxs": idxs, "origins": origins})

    return groups


def momentum_phases(origins: torch.Tensor, k, L: int, device=None):
    """Fourier phases that turn a translation orbit into a momentum-k operator.

    For an orbit with representative P_a and translates P_a(x_i) the momentum
    operator is O_a(k) = sum_i ph[k, i] P_a(x_i) with
    ph[k, i] = S_a(k) exp(-i k x_i) / sqrt(L).  For a full orbit (L
    translates) S_a = 1.  An orbit of length L_g < L (e.g. the separation-L/2
    two-site Paulis) is invariant under translation by L_g, so it only has
    weight at momenta with exp(-i k L_g) = 1; the factor
    S_a(k) = |sum_n exp(-i k n L_g)|^{1/2} keeps the normalisation and
    ``mask[k]`` flags the momenta at which the orbit exists.

    Returns ``(ph, mask)`` with shapes ``(K, L_g)`` and ``(K,)``.
    """
    if device is None:
        device = origins.device

    origins = origins.to(device=device, dtype=torch.float32)
    
    # Convert k to tensor on correct device
    if not torch.is_tensor(k):
        k = torch.tensor(k, device=device, dtype=torch.float32)
    else:
        k = k.to(device=device, dtype=torch.float32)

    # k shape: () or (K,)
    k_vec = k.reshape(-1) # (K,) even if scalar
    K = k_vec.numel()

    Lg = origins.numel()
    if Lg <= 0:
        raise ValueError("empty origins")
    if Lg == L:
        Sk = torch.ones((K,),device=device,dtype=torch.complex64)
    else:
        if L % Lg != 0:
            raise ValueError("orbit is not commensurate with system length")
        Ng = L // Lg #len(origins) is orbit size; Ng is number of orbits in L length. 
        n = torch.arange(Ng, device=device, dtype=torch.float32)
        Sk = torch.sqrt(torch.abs(torch.exp(-1j * k_vec[:, None] * (n[None, :] * float(Lg))).sum(dim=1)))
    
    mask_g = (torch.abs(Sk) > 5e-3)
    # Broadcasting:
    # scalar k  -> ang shape (La,)
    # vector k  -> ang shape (K,La)
    ang = -k[:, None] * origins[None,:] # works for scalar or vector k

    # Compute exp(i*ang)
    ph = (torch.cos(ang) + 1j * torch.sin(ang)).to(torch.complex64)
    ph = (Sk[:,None] * ph) / math.sqrt(L)

    # If k was scalar, squeeze back to (La,)
    if k.ndim == 0:
        ph = ph[0]
        
    return ph, mask_g


def prepare_orbit_cache(groups, k_list: torch.Tensor, L: int, device=None):
    """
    Precompute:
      idxs_list[b] : (Lb,) int64
      PH_list[b]   : (K,Lb) complex64
      Icat         : (S,) int64 concatenation of all idxs
      group_id     : (S,) int64 which group each entry in Icat belongs to
      PHcat        : (K,S) complex64 concatenation of all PH_list along orbit index
    """
    if device is None:
        device = k_list.device

    idxs_list = []
    PH_list = []

    Icat_chunks = []
    gid_chunks = []
    PHcat_chunks = []
    allowed_kg = []

    for a, g in enumerate(groups):
        idxs = g["idxs"].to(device=device, dtype=torch.int64)      # (La,)
        origins = g["origins"].to(device=device)                   # (La,)
        ph, mask_g = momentum_phases(origins, k_list, L, device=device)    # (K,La) complex64, #(K, ) bool
                                                                
        idxs_list.append(idxs)
        PH_list.append(ph)
        allowed_kg.append(mask_g.unsqueeze(-1)) #append (K,1)

        Icat_chunks.append(idxs)
        gid_chunks.append(torch.full((idxs.numel(),), a, device=device, dtype=torch.int64))
        PHcat_chunks.append(ph)  # (K,La)

    Icat = torch.cat(Icat_chunks, dim=0)                 # (S,)
    group_id = torch.cat(gid_chunks, dim=0)              # (S,)
    PHcat = torch.cat(PHcat_chunks, dim=1)               # (K,S)
    allowed_kg = torch.cat(allowed_kg,dim=-1)                      # (K,G)

    return idxs_list, PH_list, Icat, group_id, PHcat, allowed_kg


def expand_momentum_alphas_allk_cached(
    alpha_k: torch.Tensor,      # (Lmom, G, K) OR (Lmom, G)
    M_full: int,
    Icat: torch.Tensor,         # (S,) long
    group_id: torch.Tensor,     # (S,) long
    PHcat: torch.Tensor,        # (Lmom, S) complex64
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Vectorized expansion for ALL momenta at once using cached orbit metadata.

    Args:
      alpha_k : (Lmom,G,K) or (Lmom,G) complex tensor
      M_full  : size of full Pauli pool
      Icat    : (S,) long, concatenation of idxs across groups
      group_id: (S,) long, which group each entry in Icat belongs to
      PHcat   : (Lmom,S) complex64 phases for each momentum and orbit entry

    Returns:
      alpha_full : (Lmom, M_full, K) complex64
                  (Lmom, M_full) if K==1 / alpha_k was (Lmom,G)
    """
    if device is None:
        device = alpha_k.device

    # Normalize shapes: make alpha_k be (Lmom,G,K)
    if alpha_k.dim() == 2:
        alpha_k = alpha_k.unsqueeze(-1)  # (Lmom,G,1)
    if alpha_k.dim() != 3:
        raise ValueError(f"alpha_k must have shape (Lmom,G) or (Lmom,G,K). Got {tuple(alpha_k.shape)}")

    Lmom, G, K = alpha_k.shape

    # Move/cache tensors to the right device + dtype
    if PHcat.dtype != torch.complex64:
        PHcat = PHcat.to(torch.complex64)

    if alpha_k.dtype != torch.complex64:
        alpha_k = alpha_k.to(torch.complex64)

    # Basic shape checks
    S = Icat.numel()
    if group_id.numel() != S:
        raise ValueError(f"group_id must have same length as Icat. Got {group_id.numel()} vs {S}")
    if PHcat.shape != (Lmom, S):
        raise ValueError(f"PHcat must have shape (Lmom,S)=({Lmom},{S}). Got {tuple(PHcat.shape)}")
    if int(group_id.max().item()) >= G:
        raise ValueError(f"group_id contains values >= G. max={int(group_id.max().item())}, G={G}")

    # Allocate output
    alpha_full = torch.zeros((Lmom, M_full, K), device=device, dtype=torch.complex64)

    # Gather alpha coefficients for each orbit-entry's group:
    # alpha_sel: (Lmom, S, K)
    alpha_sel = alpha_k[:, group_id, :]

    # Multiply by phases: contrib is (Lmom, S, K)
    contrib = alpha_sel * PHcat[:, :, None]

    # Scatter-add into full pool along dim=1 using Icat.
    # Avoid expanding a gigantic (Lmom,S,K) long index tensor by looping over K (K is small, e.g. 10).
    for kk in range(K):
        alpha_full[:, :, kk].index_add_(dim=1, index=Icat, source=contrib[:, :, kk])

    return alpha_full.squeeze(-1) if K == 1 else alpha_full

