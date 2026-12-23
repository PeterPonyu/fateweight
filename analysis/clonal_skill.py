"""Brier skill of fate probabilities against clonal outcomes, corrected for the finite size of the clones."""

import numpy as np


def fill_missing(P, floor_row):
    """A scored cell without an estimate receives the shares of the terminal populations."""
    P = np.asarray(P, float).copy()
    P[~np.all(np.isfinite(P), axis=1)] = np.asarray(floor_row, float)
    return P


def brier(p, y):
    """Sum over fates of (p_k - y_k)^2, per row."""
    return ((np.asarray(p, float) - np.asarray(y, float)) ** 2).sum(1)


def by_clone(values, clone_of_row):
    """Mean of a per-row value within each clone; returns (clones, means)."""
    u, inv = np.unique(np.asarray(clone_of_row), return_inverse=True)
    return u, np.bincount(inv, weights=np.asarray(values, float), minlength=len(u)) / np.bincount(inv, minlength=len(u))


def load_clonal(path):
    z = np.load(path, allow_pickle=False)
    end_cells = np.asarray(z['end_cells'], float)
    return dict(scored=np.asarray(z['scored']), grp_id=np.asarray(z['grp_id']), grp_y=np.asarray(z['grp_y'], float),
                var_corr=np.asarray(z['var_corr'], float), floor=end_cells / end_cells.sum())


def skill_parts(Z, read_pos, P):
    """Per clone of the read cells (positions in the scored list): clones, mean score of P, mean score of the floor."""
    read_pos = np.asarray(read_pos)
    y = Z['grp_y'][read_pos]
    plug = Z['var_corr'][read_pos]
    Pf = fill_missing(np.asarray(P, float), Z['floor'])
    sm = brier(Pf, y) - plug
    sf = brier(np.tile(Z['floor'], (len(read_pos), 1)), y) - plug
    u, am = by_clone(sm, Z['grp_id'][read_pos])
    _, af = by_clone(sf, Z['grp_id'][read_pos])
    return np.asarray(u), np.asarray(am, float), np.asarray(af, float)


def skill(Z, read_pos, P):
    _, am, af = skill_parts(Z, read_pos, P)
    return 1.0 - am.sum() / af.sum()
