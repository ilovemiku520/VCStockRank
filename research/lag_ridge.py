"""Historical-window ridge and post-fit matrix SVD / joint HOSVD score replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve


def _keys(index):
    """Canonicalize the CSV and Parquet time units without dropping time information."""
    if not isinstance(index, pd.MultiIndex) or list(index.names) != ['date', 'stock']:
        raise ValueError("Expected an index named ('date', 'stock').")
    dates = pd.DatetimeIndex(index.get_level_values('date'))
    stocks = index.get_level_values('stock')
    if dates.tz is not None or dates.hasnans or stocks.hasnans:
        raise ValueError('Dates must be timezone-naive and keys must be complete.')
    keys = pd.MultiIndex.from_arrays([dates.as_unit('ns'), stocks], names=index.names)
    if not keys.is_unique:
        raise ValueError('Duplicate date-stock keys.')
    return keys


def _check_rank(k, maximum):
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= maximum:
        raise ValueError(f'Expected a positive integer up to {maximum}.')
    return k


def lag_design(factors, cols, idx, window):
    """Gather the last window observations per stock, oldest first, excluding the signal row."""
    cols = list(cols)
    index = _keys(idx)
    if not len(index) or not cols or not pd.Index(cols).is_unique or not factors.columns.is_unique:
        raise ValueError('Nonempty keys and unique feature columns are required.')
    _check_rank(window, len(factors))
    frame = factors.loc[:, cols].copy(deep=False)
    frame.index = _keys(frame.index)
    frame = frame.sort_index()
    out = np.empty((len(index), window, len(cols)), dtype=np.float64)
    found = np.zeros(len(index), dtype=bool)
    for _, group in frame.groupby(level='stock', sort=True, observed=True):
        if len(group) <= window:
            continue
        loc = index.get_indexer(group.index[window:])
        keep = loc >= 0
        if keep.any():
            values = group.to_numpy(dtype=np.float64)
            history = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)
            out[loc[keep]] = history[:-1].transpose(0, 2, 1)[keep]
            found[loc[keep]] = True
    if not found.all():
        raise ValueError(f'Missing key or insufficient history for {index[~found][0]}.')
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite values in selected histories.')
    return out


def compress(b, ranks):
    """Truncated HOSVD of lag-by-feature-by-horizon coefficients, no iterative updates."""
    if b.ndim != 3 or len(ranks) != 3:
        raise ValueError('Expected three modes and three ranks.')
    factors = []
    for axis, k in enumerate(ranks):
        a = np.moveaxis(b, axis, 0).reshape(b.shape[axis], -1)
        _check_rank(k, b.shape[axis])
        factors.append(np.linalg.svd(a, full_matrices=False)[0][:, :k])
    u, v, w = factors
    core = np.einsum('lfh,la,fb,hc->abc', b, u, v, w, optimize=True)
    recon = np.einsum('abc,la,fb,hc->lfh', core, u, v, w, optimize=True)
    return recon, (core, u, v, w)


def models(x, y, xval, yval, times, cfg, out):
    """Fit train-only scalers and ridge. Select alpha then both ranks on validation IC.

    Supply training targets in 1-, 3-, 5-day order and the one-day validation target.
    The caller owns chronological splitting, embargo and sample eligibility.
    """
    from .statistical import daily_ic

    times = _keys(times)
    x, y, xval, yval = [np.asarray(a, dtype=np.float64) for a in (x, y, xval, yval)]
    if (x.ndim != 3 or not x.size or y.shape != (len(x), 3)
            or xval.shape != (len(times), *x.shape[1:]) or yval.shape != (len(times),)
            or not len(times) or not all(np.isfinite(a).all() for a in (x, y, xval, yval))):
        raise ValueError('Expected aligned finite training and validation arrays.')
    alphas, matrix, tucker = (cfg[key] for key in ('alphas', 'matrix_ranks', 'tucker_ranks'))
    if (not len(alphas) or not len(matrix) or not len(tucker)
            or any(not np.isfinite(a) or a <= 0 for a in alphas)):
        raise ValueError('Use nonempty candidate grids and finite positive ridge penalties.')

    n, lags, features = x.shape
    flat = x.reshape(n, -1)
    mu, sd = flat.mean(0), flat.std(0)
    sd[sd == 0] = 1
    z = flat - mu
    z /= sd
    xv = (xval.reshape(len(times), -1) - mu) / sd
    ym, ys = y.mean(0), y.std(0)
    if not (ys > 0).all():
        raise ValueError('All training horizons must have varying targets.')
    g = (z.T @ z) / n
    q = (z.T @ ((y - ym) / ys)) / n
    eye = np.eye(len(g))

    def val_ic(coef):
        frame = pd.DataFrame({'score': xv @ coef.ravel(), 'target': yval}, index=times)
        ic = float(daily_ic(frame).mean())
        if not np.isfinite(ic):
            raise ValueError('Undefined validation IC. Check date groups and target variation.')
        return ic

    fits = [solve(g + a * eye, q, assume_a='pos').reshape(lags, features, 3) for a in alphas]
    full_trials = [val_ic(b[:, :, 0]) for b in fits]
    ai = int(np.argmax(full_trials))
    b = fits[ai]
    u, s, vt = np.linalg.svd(b[:, :, 0], full_matrices=False)
    mats = [(u[:, :k] * s[:k]) @ vt[:k] for k in (_check_rank(r, len(s)) for r in matrix)]
    mat_trials = [val_ic(m) for m in mats]
    mi = int(np.argmax(mat_trials))
    tucks = [compress(b, rs) for rs in tucker]
    ten_trials = [val_ic(t[0][:, :, 0]) for t in tucks]
    ti = int(np.argmax(ten_trials))
    core, left, right, horizon = tucks[ti][1]
    np.testing.assert_allclose(compress(b, b.shape)[0], b, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose((u * s) @ vt, b[:, :, 0], rtol=1e-8, atol=1e-12)

    np.savez(Path(out) / 'window_models.npz', mu=mu, sd=sd, ym=ym, ys=ys, full=b,
             svd=mats[mi], hosvd=tucks[ti][0], core=core, left=left, right=right, horizon=horizon)
    return {'alpha': alphas[ai], 'alpha_val_ic': full_trials,
            'svd_rank': matrix[mi], 'svd_val_ic': mat_trials,
            'hosvd_ranks': tucker[ti], 'hosvd_val_ic': ten_trials}


def predict(x, path):
    """Return one-day scores and cross-check direct HOSVD core contraction."""
    x = np.asarray(x, dtype=np.float64)
    with np.load(path, allow_pickle=False) as p:
        if x.ndim != 3 or not x.size or x.shape[1:] != p['svd'].shape or not np.isfinite(x).all():
            raise ValueError('Input must be finite and match the checkpoint lag and feature axes.')
        if not (p['sd'] > 0).all() or not (p['ys'] > 0).all():
            raise ValueError('Invalid checkpoint scales.')
        xx = (x.reshape(len(x), -1) - p['mu']) / p['sd']
        out = {}
        for name in ('full', 'svd', 'hosvd'):
            coef = p[name] if name == 'svd' else p[name][:, :, 0]
            out[name] = (xx @ coef.reshape(-1)) * p['ys'][0] + p['ym'][0]
            if not np.isfinite(out[name]).all():
                raise ValueError(f'Nonfinite {name} scores.')
        direct = np.einsum('nlf,la,fb,abc,c->n', xx.reshape(x.shape), p['left'], p['right'],
                           p['core'], p['horizon'][0], optimize=True)
        np.testing.assert_allclose(direct * p['ys'][0] + p['ym'][0], out['hosvd'],
                                   atol=1e-12, rtol=1e-9)
    return out


def replay(directory, verify=False):
    """Replay a frozen study using its ordered inputs and held-out keys, without labels."""
    root = Path(directory)
    tail = pd.read_parquet(root / 'lag_tail.parquet')
    design = pd.read_parquet(root / 'holdout_design.parquet', columns=['risk'])
    idx = _keys(design.index)
    path = root / 'window_models.npz'
    with np.load(path, allow_pickle=False) as p:
        window = p['svd'].shape[0]
    # Legacy checkpoints record feature names separately, in selection.json.
    manifest = root / 'selection.json'
    cols = json.loads(manifest.read_text(encoding='utf-8-sig'))['features'] if manifest.exists() else tail.columns
    scores = pd.DataFrame(predict(lag_design(tail, cols, idx, window), path), index=idx)
    if verify:
        for name in scores:
            saved = pd.read_csv(root / f'{name}_scores.csv', parse_dates=['date'],
                                dtype={'stock': str}, index_col=['date', 'stock'])
            pd.testing.assert_index_equal(idx, _keys(saved.index))
            np.testing.assert_allclose(scores[name], saved['score'], atol=1e-12, rtol=1e-9)
            np.testing.assert_allclose(design['risk'], saved['vol'], atol=1e-12, rtol=1e-9)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Frozen study directory')
    parser.add_argument('--verify', action='store_true', help='Compare against the archived score CSVs')
    parser.add_argument('--output', type=Path, help='Create a combined score CSV at a new path')
    args = parser.parse_args()
    scores = replay(args.directory, args.verify)
    if args.output:
        scores.to_csv(args.output, mode='x')
    print(f'{"Verified" if args.verify else "Replayed"} {len(scores)} date-stock rows for '
          f'{", ".join(scores.columns)}.')


if __name__ == '__main__':
    main()
