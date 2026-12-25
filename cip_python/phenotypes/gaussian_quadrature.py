import warnings

from scipy.integrate import fixed_quad


def gaussian_quadrature(func, a, b, tol=1.49e-8, rtol=1.49e-8, maxiter=50):
    """Integrate a function with Gaussian quadrature of increasing order.

    SciPy removed `scipy.integrate.quadrature` in version 1.14. This function
    follows the same steps, so that the phenotypes computed with it do not
    change. Other integrators, such as `scipy.integrate.quad`, give different
    values for narrow profiles.

    Parameters
    ----------
    func : callable
        Function of one variable that accepts and returns arrays

    a, b : float
        Limits of integration

    tol, rtol : float, optional
        The iteration stops when the difference between the last two orders is
        less than `tol`, or less than `rtol` relative to the value

    maxiter : int, optional
        Maximum order of the quadrature

    Returns
    -------
    val : float
        Value of the integral

    err : float
        Difference between the last two orders
    """
    val = err = float('inf')
    for n in range(1, max(2, maxiter) + 1):
        new_val = fixed_quad(func, a, b, n=n)[0]
        err = abs(new_val - val)
        val = new_val
        if err < tol or err < rtol * abs(val):
            break
    else:
        warnings.warn("maxiter (%d) exceeded. Latest difference = %e" %
                      (maxiter, err))
    return val, err
