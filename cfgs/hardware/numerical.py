"""Shared numerical precision tolerances and rounding helpers."""

numerical_error_tol_abs = 1e-12
numerical_tol_bit = 12
elim_nume_error = lambda x: round(x, numerical_tol_bit)


def elim_error(x, n_dig, abs_err, mod='round'):
    if mod == 'up':
        return round(x + 0.5 * abs_err, n_dig)
    elif mod == 'down':
        return round(x - 0.5 * abs_err, n_dig)
    else:
        return round(x, n_dig)
