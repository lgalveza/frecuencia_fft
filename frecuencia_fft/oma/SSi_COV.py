import numpy as np
import scipy.linalg as la

def calculate_mac(phi1, phi2):
    """
    Calculates the Modal Assurance Criterion (MAC) between two mode shapes.
    A MAC value close to 1.0 indicates the mode shapes are identical.
    """
    numerator = np.abs(np.vdot(phi1, phi2))**2
    denominator = np.real(np.vdot(phi1, phi1)) * np.real(np.vdot(phi2, phi2))
    return numerator / denominator

def ssi_cov_mining(Y, i, n, dt):
    """
    SSI-COV tailored for noisy industrial/mining environments.
    """
    l, N = Y.shape
    R = np.zeros((l, l, 2*i))
    for k in range(2*i):
        R[:, :, k] = (Y[:, k:N] @ Y[:, :N-k].T) / (N - k)

    T = np.zeros((l*i, l*i))
    for row in range(i):
        for col in range(i):
            T[row*l:(row+1)*l, col*l:(col+1)*l] = R[:, :, i + row - col]

    U, S, Vt = la.svd(T, full_matrices=False)
    U1 = U[:, :n]
    S1 = np.diag(S[:n])
    
    Obs = U1 @ np.sqrt(S1)
    O_down = Obs[:-l, :]
    O_up = Obs[l:, :]

    A = la.pinv(O_down) @ O_up
    C = Obs[:l, :]

    discrete_poles, eigvecs = la.eig(A)
    continuous_poles = np.log(discrete_poles) / dt

    fn = np.abs(continuous_poles) / (2 * np.pi)
    xi = -np.real(continuous_poles) / np.abs(continuous_poles)
    Phi = C @ eigvecs

    # ==========================================
    # INDUSTRIAL FILTERING: Damping & Nyquist
    # ==========================================
    # Mining structures rarely have damping below 0.8% or above 8%.
    # Machine harmonics will have damping very close to 0.0%.
    # This filter automatically kills the machine noise poles.
    nyquist = 1 / (2 * dt)
    valid = (xi > 0.008) & (xi < 0.08) & (fn < nyquist)
    
    return fn[valid], xi[valid], Phi[:, valid]


def ssi_cov_df(df, i, n, dt, f_min=0, f_max=None):
    """
    SSI-COV tailored for noisy industrial/mining environments using pandas.
    
    Parameters:
    -----------
    df : pandas.DataFrame
         Time-series dataframe where columns are sensors and rows are time samples.
    i  : int
         Number of block rows (time lags).
    n  : int
         System order.
    dt : float
         Sampling time step (seconds).
    """
    # 1. Extract numpy array and transpose to (l_sensors, N_samples)
    Y = df.to_numpy().T 
    l, N = Y.shape
    
    # 2. Compute Covariances and block-Toeplitz matrix
    R = np.zeros((l, l, 2*i))
    for k in range(2*i):
        R[:, :, k] = (Y[:, k:N] @ Y[:, :N-k].T) / (N - k)

    T = np.zeros((l*i, l*i))
    for row in range(i):
        for col in range(i):
            T[row*l:(row+1)*l, col*l:(col+1)*l] = R[:, :, i + row - col]

    # 3. SVD and Observability Matrix
    U, S, Vt = la.svd(T, full_matrices=False)
    U1 = U[:, :n]
    S1 = np.diag(S[:n])
    
    Obs = U1 @ np.sqrt(S1)
    O_down = Obs[:-l, :]
    O_up = Obs[l:, :]

    # 4. State-Space Matrices
    A = la.pinv(O_down) @ O_up
    C = Obs[:l, :]

    discrete_poles, eigvecs = la.eig(A)
    continuous_poles = np.log(discrete_poles) / dt

    fn = np.abs(continuous_poles) / (2 * np.pi)
    xi = -np.real(continuous_poles) / np.abs(continuous_poles)
    Phi = C @ eigvecs

    # Default the max frequency to the Nyquist limit if not provided
    nyquist = 1 / (2 * dt)
    if f_max is None or f_max > nyquist:
        f_max = nyquist

    # ==========================================
    # THE UPDATE: Apply f_min and f_max here
    # ==========================================
    valid = (xi > 0.005) & (xi < 0.08) & (fn >= f_min) & (fn <= f_max)
    
    return fn[valid], xi[valid], Phi[:, valid]