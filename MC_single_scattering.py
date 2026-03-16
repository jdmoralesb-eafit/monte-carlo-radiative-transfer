import numpy as np
import matplotlib.pyplot as plt
import os

# Compatibilidad NumPy < 2.0 (trapz) y >= 2.0 (trapezoid)
if not hasattr(np, 'trapezoid'):
    np.trapezoid = np.trapz

# ─────────────────────────────────────────────────────────────────────
#  CONFIGURACIÓN GLOBAL DE FUENTES
# ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size"        : 14,
    "axes.titlesize"   : 20,
    "axes.labelsize"   : 14,
    "xtick.labelsize"  : 14,
    "ytick.labelsize"  : 14,
    "legend.fontsize"  : 14,
    "figure.titlesize" : 20,
    "lines.linewidth"  : 2.5,
})

# ═════════════════════════════════════════════════════════════════════
#  VARIABLE DE CONTROL — selecciona el modelo de scattering
# ═════════════════════════════════════════════════════════════════════
USE_RAYLEIGH = False   # True → Rayleigh,  False → Mie

# ═════════════════════════════════════════════════════════════════════
#  PARÁMETROS — RAYLEIGH
# ═════════════════════════════════════════════════════════════════════
RAYLEIGH_GAS_NAME      = "Dry Air"
RAYLEIGH_DELTA         = 0.0279          # factor de depolarización
RAYLEIGH_Z_SOURCE      = -5000.0         # fuente 5 km antes de la capa [m]
RAYLEIGH_Z_MEDIUM_START =     0.0
RAYLEIGH_Z_MEDIUM_END  = 10000.0         # capa de 10 km [m]
RAYLEIGH_MFP           =  5000.0         # mean free path [m]
RAYLEIGH_XY_LIMIT      = 10000.0         # dominio lateral ±10 km [m]
RAYLEIGH_X_SRC         = np.linspace(-2000.0, 2000.0, 5)
RAYLEIGH_Y_SRC         = np.linspace(-2000.0, 2000.0, 5)
RAYLEIGH_N_PHOTONS     = 50000
RAYLEIGH_SEED          = 0
RAYLEIGH_NTHETA        = 2000

# ═════════════════════════════════════════════════════════════════════
#  PARÁMETROS — MIE
# ═════════════════════════════════════════════════════════════════════
MIE_RADIUS             = 0.5e-6          # radio de la partícula [m]
MIE_WAVELENGTH         = 550e-9          # longitud de onda [m]
MIE_M                  = 1.45 + 0.000j   # índice de refracción complejo (con absorción)
MIE_Z_SOURCE           = -5000.0
MIE_Z_MEDIUM_START     =     0.0
MIE_Z_MEDIUM_END       = 10000.0
MIE_MFP                =  5000.0         # mean free path (extinción) [m]
MIE_XY_LIMIT           = 10000.0
MIE_X_SRC              = np.linspace(-2000.0, 2000.0, 5)
MIE_Y_SRC              = np.linspace(-2000.0, 2000.0, 5)
MIE_N_PHOTONS          = 50000
MIE_SEED               = 0
MIE_NTHETA             = 2000

# Directorio de salida
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "MC_single_scattering_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                  PARTE 1: FÍSICA — MIE                           ║
# ╚═══════════════════════════════════════════════════════════════════╝

def size_parameter(radius, wavelength, n_medium=1.0):
    wavelength_medium = wavelength / n_medium
    return 2.0 * np.pi * radius / wavelength_medium


def N_max_wiscombe(x):
    return int(np.floor(x + 4*x**(1/3) + 2))


def riccati_bessel(x, Nmax):
    psi     = np.zeros(Nmax+1, dtype=np.complex128)
    chi     = np.zeros(Nmax+1, dtype=np.complex128)
    xi      = np.zeros(Nmax+1, dtype=np.complex128)
    psi_der = np.zeros(Nmax+1, dtype=np.complex128)
    xi_der  = np.zeros(Nmax+1, dtype=np.complex128)

    psi[0] = np.sin(x)
    psi[1] = np.sin(x)/x - np.cos(x)
    chi[0] = np.cos(x)
    chi[1] = np.cos(x)/x + np.sin(x)

    for n in range(1, Nmax):
        psi[n+1] = ((2*n+1)/x)*psi[n] - psi[n-1]
        chi[n+1] = ((2*n+1)/x)*chi[n] - chi[n-1]

    xi = psi + 1j*chi

    psi_der[0] = np.cos(x)
    xi_der[0]  = np.cos(x) - 1j*np.sin(x)

    for n in range(1, Nmax+1):
        psi_der[n] = psi[n-1] - n/x * psi[n]
        xi_der[n]  = xi[n-1]  - n/x * xi[n]

    return psi, psi_der, xi, xi_der


def log_derivative(mx, Nmax):
    D = np.zeros(Nmax+1, dtype=np.complex128)
    D[Nmax] = 0.0 + 0.0j
    for n in range(Nmax, 0, -1):
        D[n-1] = n/mx - 1.0/(D[n] + n/mx)
    return D


def mie_coefficients(m, x, Nmax, psi, xi):
    D  = log_derivative(m*x, Nmax)
    an = np.zeros(Nmax, dtype=np.complex128)
    bn = np.zeros(Nmax, dtype=np.complex128)

    for n in range(1, Nmax+1):
        psi_n   = psi[n];   psi_nm1 = psi[n-1]
        xi_n    = xi[n];    xi_nm1  = xi[n-1]

        num_a = (D[n]/m + n/x)*psi_n - psi_nm1
        den_a = (D[n]/m + n/x)*xi_n  - xi_nm1
        num_b = (m*D[n]  + n/x)*psi_n - psi_nm1
        den_b = (m*D[n]  + n/x)*xi_n  - xi_nm1

        an[n-1] = num_a / den_a
        bn[n-1] = num_b / den_b

    return an, bn


def mie_efficiencies(m, radius, wavelength, n_medium=1.0):
    """
    Calcula las eficiencias de Mie: Qext, Qsca, Qabs y el albedo
    de scattering simple (SSA = Qsca / Qext).

        Qext = (2/x²) Σ (2n+1) Re{aₙ + bₙ}
        Qsca = (2/x²) Σ (2n+1) (|aₙ|² + |bₙ|²)
        Qabs = Qext - Qsca
        SSA  = Qsca / Qext
    """
    x    = size_parameter(radius, wavelength, n_medium)
    Nmax = N_max_wiscombe(x)
    psi, psi_der, xi, xi_der = riccati_bessel(x, Nmax)
    an, bn = mie_coefficients(m, x, Nmax, psi, xi)

    ns   = np.arange(1, Nmax+1)
    fac  = 2.0 * ns + 1.0
    Qext = (2.0 / x**2) * np.sum(fac * np.real(an + bn))
    Qsca = (2.0 / x**2) * np.sum(fac * (np.abs(an)**2 + np.abs(bn)**2))
    Qabs = Qext - Qsca
    SSA  = Qsca / Qext if Qext > 0 else 1.0
    SSA  = min(SSA, 1.0)  # clamp por estabilidad numérica
    Qabs = max(Qabs, 0.0)

    return Qext, Qsca, Qabs, SSA


def angular_functions(theta, Nmax):
    mu   = np.cos(theta)
    pi_n = np.zeros(Nmax+1)
    tau  = np.zeros(Nmax+1)
    pi_n[1] = 1.0

    for n in range(2, Nmax+1):
        pi_n[n] = ((2*n-1)/(n-1))*mu*pi_n[n-1] - (n/(n-1))*pi_n[n-2]

    for n in range(1, Nmax+1):
        tau[n] = n*mu*pi_n[n] - (n+1)*pi_n[n-1]

    return pi_n, tau


def mie_S1_S2(theta, an, bn, Nmax):
    pi_n, tau = angular_functions(theta, Nmax)
    S1 = 0.0 + 0.0j
    S2 = 0.0 + 0.0j
    for n in range(1, Nmax+1):
        factor = (2*n+1)/(n*(n+1))
        S1 += factor*(an[n-1]*pi_n[n] + bn[n-1]*tau[n])
        S2 += factor*(an[n-1]*tau[n]  + bn[n-1]*pi_n[n])
    return S1, S2


def mie_phase_function(radius, wavelength, m, n_medium=1.0, Ntheta=1000):
    theta = np.linspace(0, np.pi, Ntheta)
    x     = size_parameter(radius, wavelength, n_medium)
    Nmax  = N_max_wiscombe(x)

    psi, psi_der, xi, xi_der = riccati_bessel(x, Nmax)
    an, bn = mie_coefficients(m, x, Nmax, psi, xi)

    S11 = np.zeros(Ntheta)
    for i in range(Ntheta):
        S1, S2 = mie_S1_S2(theta[i], an, bn, Nmax)
        S11[i] = (np.abs(S1)**2 + np.abs(S2)**2) / 2

    integral = np.trapezoid(S11 * np.sin(theta), theta) * 2*np.pi
    P   = S11 / integral
    pdf = 2*np.pi * P * np.sin(theta)

    return theta, P, pdf


def mie_mueller_matrix_grid(radius, wavelength, m, n_medium=1.0, Ntheta=1000):
    theta = np.linspace(0, np.pi, Ntheta)
    x     = size_parameter(radius, wavelength, n_medium)
    Nmax  = N_max_wiscombe(x)

    psi, psi_der, xi, xi_der = riccati_bessel(x, Nmax)
    an, bn = mie_coefficients(m, x, Nmax, psi, xi)

    M = np.zeros((4, 4, Ntheta))
    for i in range(Ntheta):
        S1, S2 = mie_S1_S2(theta[i], an, bn, Nmax)
        s11 = 0.5 * (np.abs(S2)**2 + np.abs(S1)**2)
        s12 = 0.5 * (np.abs(S2)**2 - np.abs(S1)**2)
        s33 = np.real(S2 * np.conj(S1))
        s34 = np.imag(S2 * np.conj(S1))

        M[0, 0, i] = s11
        M[0, 1, i] = s12
        M[1, 0, i] = s12
        M[1, 1, i] = s11
        M[2, 2, i] = s33
        M[2, 3, i] = s34
        M[3, 2, i] = -s34
        M[3, 3, i] = s33

    return theta, M


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                  PARTE 2: FÍSICA — RAYLEIGH                      ║
# ╚═══════════════════════════════════════════════════════════════════╝

def rayleigh_phase_matrix(Theta, delta):
    c2 = np.cos(Theta)**2
    c  = np.cos(Theta)
    N  = len(Theta)

    prefactor = (3.0 * (1.0 - delta)) / (4.0 * (1.0 + delta / 2.0))

    P = np.zeros((4, 4, N))
    P[0, 0] = c2 + 1.0 + 2.0*delta / (1.0 - delta)
    P[0, 1] = c2 - 1.0
    P[1, 0] = c2 - 1.0
    P[1, 1] = c2 + 1.0
    P[2, 2] = 2.0 * c
    P[3, 3] = 2.0 * ((1.0 - 3.0*delta) / (1.0 - delta)) * c

    P *= prefactor
    return P


def rayleigh_phase_function(delta, Ntheta=2000):
    theta = np.linspace(0, np.pi, Ntheta)
    Pmat  = rayleigh_phase_matrix(theta, delta)
    a1    = Pmat[0, 0]

    integral = np.trapezoid(a1 * np.sin(theta), theta) * 2*np.pi
    P_norm   = a1 / integral
    pdf      = 2*np.pi * P_norm * np.sin(theta)

    return theta, P_norm, pdf


# ╔═══════════════════════════════════════════════════════════════════╗
# ║        PARTE 2b: POLARIZACIÓN — ROTACIONES DE STOKES             ║
# ╚═══════════════════════════════════════════════════════════════════╝

def stokes_rotation_matrix(phi):
    N = len(phi)
    c2 = np.cos(2.0 * phi)
    s2 = np.sin(2.0 * phi)

    L = np.zeros((N, 4, 4))
    L[:, 0, 0] = 1.0
    L[:, 1, 1] = c2
    L[:, 1, 2] = s2
    L[:, 2, 1] = -s2
    L[:, 2, 2] = c2
    L[:, 3, 3] = 1.0
    return L


def init_polarization_basis(direction):
    N = direction.shape[0]
    dx, dy, dz = direction[:, 0], direction[:, 1], direction[:, 2]

    parallel_z = np.abs(dz) > 0.9999
    aux_x = np.where(parallel_z, 0.0, 0.0)
    aux_y = np.where(parallel_z, 1.0, 0.0)
    aux_z = np.where(parallel_z, 0.0, 1.0)

    ex = dy * aux_z - dz * aux_y
    ey = dz * aux_x - dx * aux_z
    ez = dx * aux_y - dy * aux_x
    norm = np.sqrt(ex**2 + ey**2 + ez**2)
    norm = np.where(norm < 1e-15, 1.0, norm)
    ex /= norm;  ey /= norm;  ez /= norm
    e_perp = np.stack([ex, ey, ez], axis=1)

    px = dy * ez - dz * ey
    py = dz * ex - dx * ez
    pz = dx * ey - dy * ex
    e_par = np.stack([px, py, pz], axis=1)

    return e_perp, e_par


def apply_mueller_scattering(stokes, direction, e_perp, e_par,
                             theta_s, phi_s, mueller_grid, theta_grid):
    N = len(theta_s)

    # 1. Nueva dirección
    dx, dy, dz = direction[:, 0], direction[:, 1], direction[:, 2]
    sin_t = np.sin(theta_s);  cos_t = np.cos(theta_s)
    sin_p = np.sin(phi_s);    cos_p = np.cos(phi_s)

    ux, uy, uz = e_perp[:, 0], e_perp[:, 1], e_perp[:, 2]
    vx, vy, vz = e_par[:, 0],  e_par[:, 1],  e_par[:, 2]

    nx = sin_t * cos_p * ux + sin_t * sin_p * vx + cos_t * dx
    ny = sin_t * cos_p * uy + sin_t * sin_p * vy + cos_t * dy
    nz = sin_t * cos_p * uz + sin_t * sin_p * vz + cos_t * dz
    norm_n = np.sqrt(nx**2 + ny**2 + nz**2)
    norm_n = np.where(norm_n < 1e-15, 1.0, norm_n)
    nx /= norm_n;  ny /= norm_n;  nz /= norm_n
    d_new = np.stack([nx, ny, nz], axis=1)

    # 2. Plano de scattering
    cross_x = dy * nz - dz * ny
    cross_y = dz * nx - dx * nz
    cross_z = dx * ny - dy * nx
    cross_norm = np.sqrt(cross_x**2 + cross_y**2 + cross_z**2)

    safe_norm = np.where(cross_norm < 1e-12, 1.0, cross_norm)
    n_scat_x = cross_x / safe_norm
    n_scat_y = cross_y / safe_norm
    n_scat_z = cross_z / safe_norm
    e_perp_scat = np.stack([n_scat_x, n_scat_y, n_scat_z], axis=1)

    # 3. Ángulo φ₁
    cos_phi1 = np.sum(e_perp * e_perp_scat, axis=1)
    sin_phi1 = np.sum(e_par  * e_perp_scat, axis=1)
    phi1 = np.arctan2(sin_phi1, cos_phi1)

    is_degenerate = cross_norm < 1e-12
    phi1 = np.where(is_degenerate, 0.0, phi1)

    # 4. Rotar Stokes al plano de scattering
    L1 = stokes_rotation_matrix(phi1)
    stokes_rot = np.einsum('nij,nj->ni', L1, stokes)

    # 5. Interpolar Mueller y aplicar
    M_interp = np.zeros((N, 4, 4))
    for i in range(4):
        for j in range(4):
            M_interp[:, i, j] = np.interp(theta_s, theta_grid, mueller_grid[i, j])

    stokes_scat = np.einsum('nij,nj->ni', M_interp, stokes_rot)

    # 6. Renormalizar para conservar energía
    I_old = stokes[:, 0].copy()
    I_new = stokes_scat[:, 0]
    safe_I = np.where(np.abs(I_new) < 1e-30, 1.0, I_new)
    scale_factor = I_old / safe_I
    stokes_scat *= scale_factor[:, np.newaxis]

    # 7. Nueva base de polarización
    e_perp_new = np.where(is_degenerate[:, np.newaxis],
                          (np.cos(phi_s)[:, np.newaxis] * e_perp +
                           np.sin(phi_s)[:, np.newaxis] * e_par),
                          e_perp_scat)

    dot_dn = np.sum(e_perp_new * d_new, axis=1)
    e_perp_new = e_perp_new - dot_dn[:, np.newaxis] * d_new
    norm_ep = np.sqrt(np.sum(e_perp_new**2, axis=1))
    norm_ep = np.where(norm_ep < 1e-15, 1.0, norm_ep)
    e_perp_new /= norm_ep[:, np.newaxis]

    e_par_new = np.cross(d_new, e_perp_new)

    return stokes_scat, d_new, e_perp_new, e_par_new


# ╔═══════════════════════════════════════════════════════════════════╗
# ║          PARTE 3: MONTE CARLO — SINGLE SCATTERING                ║
# ╚═══════════════════════════════════════════════════════════════════╝

def build_cdf(theta_grid, pdf_grid):
    cdf = np.zeros_like(pdf_grid)
    for i in range(1, len(theta_grid)):
        cdf[i] = cdf[i-1] + 0.5*(pdf_grid[i-1] + pdf_grid[i])*(theta_grid[i] - theta_grid[i-1])
    cdf /= cdf[-1]

    def sampler(U):
        return np.interp(U, cdf, theta_grid)

    return cdf, sampler


def intersect_box(pos, direction, z_start, z_end, xy_limit):
    """
    Calcula la distancia t > 0 a la que un rayo (pos + t·direction)
    sale de la caja [−xy_limit, xy_limit]² × [z_start, z_end].
    Si el fotón ya está fuera, retorna 0.
    """
    N = pos.shape[0]
    t_exit = np.full(N, np.inf)

    for axis in range(3):
        p = pos[:, axis]
        d = direction[:, axis]
        nz = np.abs(d) > 1e-15

        if axis < 2:
            lo, hi = -xy_limit, xy_limit
        else:
            lo, hi = z_start, z_end

        t_lo = np.where(nz, (lo - p) / np.where(nz, d, 1.0), np.inf)
        t_hi = np.where(nz, (hi - p) / np.where(nz, d, 1.0), np.inf)

        # Solo considerar t > 0 (hacia adelante)
        t_lo = np.where(t_lo > 1e-10, t_lo, np.inf)
        t_hi = np.where(t_hi > 1e-10, t_hi, np.inf)

        t_axis = np.minimum(t_lo, t_hi)
        t_exit = np.minimum(t_exit, t_axis)

    return t_exit


def classify_exit(pos_exit, z_start, z_end, xy_limit):
    """
    Clasifica el tipo de salida según la posición final.
    """
    N = len(pos_exit)
    exit_type = np.full(N, 'lateral', dtype=object)

    for i in range(N):
        z = pos_exit[i, 2]
        x, y = pos_exit[i, 0], pos_exit[i, 1]

        if z >= z_end - 1e-6:
            exit_type[i] = 'transmitted'
        elif z <= z_start + 1e-6:
            exit_type[i] = 'reflected'
        else:
            exit_type[i] = 'lateral'

    return exit_type


def run_single_scattering(
    # ── Parámetros Mie ──
    radius         = 0.5e-6,
    wavelength     = 550e-9,
    m              = 1.45 + 0.005j,
    n_medium_opt   = 1.0,
    # ── Parámetros Rayleigh ──
    use_rayleigh   = False,
    delta          = 0.0279,
    # ── Geometría ──
    z_medium_start = 0.0,
    z_medium_end   = 10000.0,
    xy_limit       = 10000.0,
    x_source       = None,
    y_source       = None,
    z_source       = -5000.0,
    # ── Control MC ──
    n_photons      = 50000,
    seed           = 42,
    Ntheta         = 2000,
):
    """
    Simulación Monte Carlo de SINGLE SCATTERING polarizado.

    Cada fotón:
      1. Entra al medio propagándose en +z
      2. Llega al punto medio de la capa (z_scatter = (z_start + z_end)/2)
      3. Se decide si es absorbido (prob. 1 − SSA) → se elimina
      4. Si es dispersado (prob. SSA) → se aplica scattering con
         Mueller matrix y se propaga en línea recta hasta salir del dominio
    """
    rng = np.random.default_rng(seed)

    # ── 1. Función de fase, Mueller, y SSA ─────────────────────────
    if use_rayleigh:
        print(f"Calculando phase function de Rayleigh (δ = {delta})...",
              flush=True)
        theta_grid, P_grid, pdf_grid = rayleigh_phase_function(delta, Ntheta)
        mueller_grid = rayleigh_phase_matrix(theta_grid, delta)
        SSA = 1.0   # Rayleigh puro: sin absorción
        print(f"  SSA (Rayleigh) = {SSA:.4f}  (sin absorción)")
    else:
        print("Calculando phase function de Mie...", flush=True)
        theta_grid, P_grid, pdf_grid = mie_phase_function(
            radius, wavelength, m, n_medium=n_medium_opt, Ntheta=Ntheta
        )
        _, mueller_grid = mie_mueller_matrix_grid(
            radius, wavelength, m, n_medium=n_medium_opt, Ntheta=Ntheta
        )
        Qext, Qsca, Qabs, SSA = mie_efficiencies(
            m, radius, wavelength, n_medium_opt
        )
        print(f"  Qext = {Qext:.4f},  Qsca = {Qsca:.4f},  Qabs = {Qabs:.4f}")
        print(f"  SSA (albedo de scattering simple) = {SSA:.4f}")

    cdf_grid, sample_theta = build_cdf(theta_grid, pdf_grid)
    g = float(np.trapezoid(np.cos(theta_grid)*pdf_grid, theta_grid))
    print(f"  Ntheta={Ntheta}, g (factor de asimetría) ≈ {g:.4f}")

    # ── 2. Posiciones iniciales ────────────────────────────────────
    if x_source is None:
        x_source = np.linspace(-2000.0, 2000.0, 5)
    if y_source is None:
        y_source = np.linspace(-2000.0, 2000.0, 5)

    XX, YY = np.meshgrid(x_source, y_source)
    pos0_x = XX.ravel();  pos0_y = YY.ravel()
    N_grid = len(pos0_x)

    idx = np.arange(n_photons) % N_grid
    pos0_x = pos0_x[idx]
    pos0_y = pos0_y[idx]

    print(f"Simulando {n_photons} fotones (single scattering, polarizado)...",
          flush=True)

    # ── 3. Inicializar ─────────────────────────────────────────────
    pos = np.zeros((n_photons, 3))
    pos[:, 0] = pos0_x
    pos[:, 1] = pos0_y
    pos[:, 2] = z_source

    direction = np.zeros((n_photons, 3))
    direction[:, 2] = 1.0

    # Vector de Stokes: luz no polarizada
    stokes = np.zeros((n_photons, 4))
    stokes[:, 0] = 1.0

    # Base de polarización
    e_perp, e_par = init_polarization_basis(direction)

    # ── 4. Propagar al inicio del medio ────────────────────────────
    pos[:, 2] = z_medium_start

    # Guardar punto de entrada para trayectorias
    paths_entry = pos.copy()

    # ── 5. Punto de scattering fijo en la mitad del medio ──────────
    z_scatter = (z_medium_start + z_medium_end) / 2.0
    print(f"  Punto de scattering fijo en z = {z_scatter/1000:.1f} km "
          f"(mitad del medio)")

    # Todos los fotones interactúan en el punto medio
    interacts = np.ones(n_photons, dtype=bool)
    direct    = np.zeros(n_photons, dtype=bool)

    n_interact = n_photons
    n_direct   = 0
    print(f"  Fotones con interacción en el medio: {n_interact}")
    print(f"  Fotones transmitidos directamente  : {n_direct}")

    # Arrays de salida
    exit_type   = np.full(n_photons, 'active', dtype=object)
    stokes_out  = np.zeros((n_photons, 4))
    pos_out     = np.zeros((n_photons, 3))

    # Trayectorias: lista de arrays (cada una con 2-4 puntos)
    paths = [None] * n_photons

    # ── 7. Todos los fotones interactúan en z_scatter ────────────
    if True:
        idx_i = np.where(interacts)[0]
        n_i = len(idx_i)

        # Posición de interacción: punto fijo en la mitad del medio
        pos_int = pos[idx_i].copy()
        pos_int[:, 2] = z_scatter

        # 8a. Decidir absorción vs scattering
        U_abs = rng.uniform(0.0, 1.0, n_i)
        is_absorbed = U_abs > SSA
        is_scattered = ~is_absorbed

        n_abs  = int(np.sum(is_absorbed))
        n_scat = int(np.sum(is_scattered))
        print(f"  Fotones absorbidos               : {n_abs}  "
              f"({100*n_abs/n_photons:.1f}%)")
        print(f"  Fotones dispersados (scattered)  : {n_scat}")

        # Absorbidos: marcar y guardar trayectoria hasta punto de absorción
        if n_abs > 0:
            abs_local = np.where(is_absorbed)[0]
            abs_idx   = idx_i[abs_local]
            exit_type[abs_idx] = 'absorbed'
            pos_out[abs_idx]    = pos_int[abs_local]
            stokes_out[abs_idx] = 0.0  # energía absorbida

            for li, gi in enumerate(abs_idx):
                paths[gi] = np.array([
                    [pos0_x[gi], pos0_y[gi], z_source],
                    [pos0_x[gi], pos0_y[gi], z_medium_start],
                    pos_int[abs_local[li]],
                ])

        # Scattered: aplicar scattering y propagar hasta salir del dominio
        if n_scat > 0:
            scat_local = np.where(is_scattered)[0]
            scat_idx   = idx_i[scat_local]

            # Muestrear ángulos
            theta_s = sample_theta(
                np.clip(rng.uniform(0.0, 1.0, n_scat), 1e-15, 1.0))
            phi_s = rng.uniform(0.0, 2*np.pi, n_scat)

            # Aplicar Mueller scattering
            s_new, d_new, ep_new, epar_new = apply_mueller_scattering(
                stokes[scat_idx], direction[scat_idx],
                e_perp[scat_idx], e_par[scat_idx],
                theta_s, phi_s,
                mueller_grid, theta_grid
            )

            # Propagar en línea recta hasta salir de la caja
            pos_scat = pos_int[scat_local]
            t_exit = intersect_box(pos_scat, d_new,
                                   z_medium_start, z_medium_end, xy_limit)

            pos_exit_s = pos_scat + t_exit[:, np.newaxis] * d_new

            # Clasificar salida
            et_scat = classify_exit(pos_exit_s,
                                    z_medium_start, z_medium_end, xy_limit)

            pos_out[scat_idx]    = pos_exit_s
            stokes_out[scat_idx] = s_new
            exit_type[scat_idx]  = et_scat

            for li, gi in enumerate(scat_idx):
                paths[gi] = np.array([
                    [pos0_x[gi], pos0_y[gi], z_source],
                    [pos0_x[gi], pos0_y[gi], z_medium_start],
                    pos_scat[li],
                    pos_exit_s[li],
                ])

    # ── 9. Estadísticas ────────────────────────────────────────────
    n_trans = int(np.sum(exit_type == 'transmitted'))
    n_refl  = int(np.sum(exit_type == 'reflected'))
    n_lat   = int(np.sum(exit_type == 'lateral'))
    n_abs_t = int(np.sum(exit_type == 'absorbed'))

    stats = {
        "n_photons"                    : n_photons,
        "transmitted (salida frontal)" : n_trans,
        "reflected   (retorno)"        : n_refl,
        "lateral     (escape XY)"      : n_lat,
        "absorbed    (absorbidos)"     : n_abs_t,
        "SSA"                          : SSA,
        "direct_transmitted"           : n_direct,
        "scattered"                    : n_scat if n_interact > 0 else 0,
    }

    # Polarización de transmitidos
    if n_trans > 0:
        mask_t = exit_type == 'transmitted'
        S_t = stokes_out[mask_t]
        I_t, Q_t, U_t, V_t = S_t[:, 0], S_t[:, 1], S_t[:, 2], S_t[:, 3]
        safe_I = np.where(np.abs(I_t) > 1e-30, I_t, 1.0)
        dolp_t = np.sqrt(Q_t**2 + U_t**2) / safe_I
        stats["DoLP_mean_transmitted"] = float(np.mean(dolp_t))
        stats["Q/I_mean_transmitted"]  = float(np.mean(Q_t / safe_I))
        stats["U/I_mean_transmitted"]  = float(np.mean(U_t / safe_I))
        stats["V/I_mean_transmitted"]  = float(np.mean(V_t / safe_I))

    print(f"\n  {'─'*50}")
    print(f"  {'ESTADÍSTICAS DE SALIDA (SINGLE SCATTERING)':^50}")
    print(f"  {'─'*50}")
    print(f"  Punto de scattering              : z = "
          f"{z_scatter/1000:.1f} km (mitad del medio)")
    print(f"  Transmitidos  (cara frontal z_end)  : {n_trans:6d}  "
          f"({100*n_trans/n_photons:.1f}%)")
    print(f"  Reflejados    (retorno z_start)     : {n_refl:6d}  "
          f"({100*n_refl/n_photons:.1f}%)")
    print(f"  Laterales     (escape XY)           : {n_lat:6d}  "
          f"({100*n_lat/n_photons:.1f}%)")
    print(f"  Absorbidos                          : {n_abs_t:6d}  "
          f"({100*n_abs_t/n_photons:.1f}%)")
    print(f"  SSA (albedo de scattering simple)   : {SSA:.4f}")
    if n_trans > 0:
        print(f"  DoLP medio (transmitidos)           : "
              f"{stats['DoLP_mean_transmitted']:.4f}")
        print(f"  ⟨Q/I⟩ transmitidos                  : "
              f"{stats['Q/I_mean_transmitted']:.4f}")
        print(f"  ⟨U/I⟩ transmitidos                  : "
              f"{stats['U/I_mean_transmitted']:.4f}")
        print(f"  ⟨V/I⟩ transmitidos                  : "
              f"{stats['V/I_mean_transmitted']:.4f}")
    print(f"  {'─'*50}")

    paths_np = [p for p in paths if p is not None]
    exit_type_clean = exit_type[exit_type != 'active']

    return (paths_np, exit_type_clean, stats,
            theta_grid, P_grid, pdf_grid, cdf_grid, stokes_out)


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                     PARTE 4: PLOTS                                ║
# ╚═══════════════════════════════════════════════════════════════════╝

def plot_distributions(theta_grid, P_grid, pdf_grid, cdf_grid,
                       model_label="Mie", subtitle=""):
    theta_deg = theta_grid * 180 / np.pi
    g = float(np.trapezoid(np.cos(theta_grid)*pdf_grid, theta_grid))

    fig = plt.figure(figsize=(24, 7))
    fig.suptitle(
        f"Distribuciones angulares — {model_label} (Single Scattering)\n"
        f"{subtitle}",
        fontweight='bold'
    )

    # Panel 1: Phase function polar
    ax_polar = fig.add_subplot(1, 3, 1, projection='polar')
    P_rel = P_grid / P_grid.max()
    theta_full = np.concatenate([theta_grid, 2*np.pi - theta_grid[::-1]])
    P_full     = np.concatenate([P_rel, P_rel[::-1]])
    if model_label == "Rayleigh":
        ax_polar.plot(theta_full, P_full, color='steelblue', linewidth=1.8)
        scale_lbl = "lineal"
    else:
        ax_polar.semilogy(theta_full, P_full, color='steelblue', linewidth=1.8)
        scale_lbl = "log"
    ax_polar.fill_between(theta_full, P_full, alpha=0.15, color='steelblue')
    ax_polar.set_theta_zero_location('N')
    ax_polar.set_theta_direction(-1)
    ax_polar.set_title(f"Funcion de fase — {model_label}\n(escala {scale_lbl})",
                       pad=20)

    # Panel 2: PDF
    ax = fig.add_subplot(1, 3, 2)
    ax.plot(theta_deg, pdf_grid, color='darkorange', linewidth=1.8)
    ax.fill_between(theta_deg, pdf_grid, alpha=0.2, color='darkorange')
    theta_g_deg = np.degrees(np.arccos(np.clip(g, -1, 1)))
    ax.axvline(theta_g_deg, color='crimson', linestyle='--', linewidth=1.2,
               label=f'g = {g:.3f}  →  θ_g = {theta_g_deg:.1f}°')
    ax.set_xlabel("Ángulo θ (grados)")
    ax.set_ylabel("pdf(θ)  [rad⁻¹]")
    ax.set_title("Densidad de probabilidad angular (PDF)")
    ax.set_xlim(0, 180)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 3: CDF
    ax = fig.add_subplot(1, 3, 3)
    ax.plot(theta_deg, cdf_grid, color='seagreen', linewidth=1.8)
    ax.fill_between(theta_deg, cdf_grid, alpha=0.15, color='seagreen')
    for prob, ls in [(0.25, ':'), (0.50, '--'), (0.75, ':')]:
        theta_q = float(np.interp(prob, cdf_grid, theta_grid)) * 180/np.pi
        ax.axhline(prob, color='slategray', linestyle=ls, linewidth=0.9)
        ax.axvline(theta_q, color='slategray', linestyle=ls, linewidth=0.9,
                   label=f'CDF = {prob:.0%}  →  {theta_q:.1f}°')
    ax.set_xlabel("Ángulo θ (grados)")
    ax.set_ylabel("CDF(θ)")
    ax.set_title("Función de distribución acumulada (CDF)")
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{model_label}_distributions.png"),
                dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Plot de distribuciones guardado en {model_label}_distributions.png")


def plot_3d_trajectories(paths, exit_type,
                         z_source, z_medium_start, z_medium_end,
                         title="Single Scattering — Monte Carlo",
                         max_paths_to_plot=500,
                         alpha=0.55, lw=0.8):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(13, 9))
    ax  = fig.add_subplot(111, projection='3d')

    paths_show = paths[:max_paths_to_plot] if max_paths_to_plot else paths
    exit_show  = exit_type[:max_paths_to_plot] if max_paths_to_plot else exit_type

    z_range = abs(z_medium_end - z_source)
    if z_range >= 0.5:
        scale, unit_lbl, fmt = 1e-3, "km", ".2f"
    elif z_range >= 5e-4:
        scale, unit_lbl, fmt = 1.0, "m", ".1f"
    else:
        scale, unit_lbl, fmt = 1e6, "µm", ".0f"

    all_pts = np.vstack(paths_show) * scale
    xL, xH  = all_pts[:, 0].min(), all_pts[:, 0].max()
    yL, yH  = all_pts[:, 1].min(), all_pts[:, 1].max()
    mg = max(0.01 * scale, (xH - xL) * 0.06)
    xL -= mg;  xH += mg;  yL -= mg;  yH += mg

    z0 = z_source       * scale
    z1 = z_medium_start * scale
    z2 = z_medium_end   * scale

    def draw_box_region(zbot, ztop, color, face_alpha):
        XX, YY = np.meshgrid([xL, xH], [yL, yH])
        for zf in [zbot, ztop]:
            ax.plot_surface(XX, YY, np.full_like(XX, zf),
                            color=color, alpha=face_alpha)
        for xw in [xL, xH]:
            ZZ = np.array([[zbot, ztop], [zbot, ztop]])
            YW = np.array([[yL, yL], [yH, yH]])
            XW = np.full_like(ZZ, xw)
            ax.plot_surface(XW, YW, ZZ, color=color, alpha=face_alpha)
        for yw in [yL, yH]:
            ZZ = np.array([[zbot, ztop], [zbot, ztop]])
            XW = np.array([[xL, xL], [xH, xH]])
            YW = np.full_like(ZZ, yw)
            ax.plot_surface(XW, YW, ZZ, color=color, alpha=face_alpha)
        corners_x = [xL, xH, xH, xL, xL]
        corners_y = [yL, yL, yH, yH, yL]
        for zf in [zbot, ztop]:
            ax.plot(corners_x, corners_y, [zf]*5,
                    color=color, linewidth=1.0, alpha=0.8)
        for xi, yi in [(xL, yL), (xH, yL), (xH, yH), (xL, yH)]:
            ax.plot([xi, xi], [yi, yi], [zbot, ztop],
                    color=color, linewidth=1.0, alpha=0.8)

    draw_box_region(z0, z1, color='royalblue', face_alpha=0.10)
    draw_box_region(z1, z2, color='dimgray',   face_alpha=0.12)

    color_map = {
        'transmitted': ('mediumseagreen', 'Transmitido (frontal)'),
        'reflected'  : ('tomato',         'Reflejado (retorno)'),
        'lateral'    : ('darkorange',     'Lateral (escape XY)'),
        'absorbed'   : ('black',          'Absorbido'),
    }
    plotted = set()
    for path, et in zip(paths_show, exit_show):
        if et not in color_map:
            continue
        col, lbl = color_map[et]
        p = path * scale
        ax.plot(p[:, 0], p[:, 1], p[:, 2],
                color=col, alpha=alpha, linewidth=lw,
                label=(lbl if lbl not in plotted else None))
        plotted.add(lbl)

    region_patches = [
        Patch(facecolor='royalblue', alpha=0.5,
              label=f'Espacio libre  [{z0:{fmt}}, {z1:{fmt}}] {unit_lbl}'),
        Patch(facecolor='dimgray',   alpha=0.5,
              label=f'Medio scattering  [{z1:{fmt}}, {z2:{fmt}}] {unit_lbl}'),
    ]
    exit_handles = []
    for key in ['transmitted', 'reflected', 'lateral', 'absorbed']:
        if color_map[key][1] in plotted:
            col, lbl = color_map[key]
            exit_handles.append(
                Line2D([0], [0], color=col, linewidth=4.0, label=lbl))

    leg1 = ax.legend(handles=region_patches, loc='upper left',
                     fontsize=14, title='Regiones', title_fontsize=16)
    ax.add_artist(leg1)
    ax.legend(handles=exit_handles, loc='upper right', fontsize=16,
              title='Tipo de salida', title_fontsize=18)

    ax.set_xlabel(f"x ({unit_lbl})")
    ax.set_ylabel(f"y ({unit_lbl})")
    ax.set_zlabel(f"z ({unit_lbl})")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "SS_trajectories_3D.png"),
                dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Plot 3-D guardado en SS_trajectories_3D.png  (ejes en {unit_lbl})")


def plot_exit_statistics(stats, n_photons):
    labels  = ['Transmitido\n(frontal)', 'Reflejado\n(retorno)',
               'Lateral\n(escape XY)']
    keys    = ['transmitted (salida frontal)', 'reflected   (retorno)',
               'lateral     (escape XY)']
    colors  = ['mediumseagreen', 'tomato', 'darkorange']
    valores = [stats.get(k, 0) for k in keys]
    porcs   = [100*v/n_photons for v in valores]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"Estadísticas de salida (Single Scattering) — "
                 f"{n_photons} fotones", fontweight='bold')

    bars = ax1.bar(labels, valores, color=colors, edgecolor='black',
                   linewidth=0.7, alpha=0.85)
    for bar, v, p in zip(bars, valores, porcs):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + max(max(valores), 1)*0.01,
                 f'{v}  ({p:.1f}%)', ha='center', va='bottom', fontsize=12)
    ax1.set_ylabel("Número de fotones")
    ax1.set_title("Conteo por tipo de salida")
    ax1.set_ylim(0, max(max(valores), 1)*1.25)
    ax1.grid(axis='y', alpha=0.3)

    nz = [(v, c, l) for v, c, l in zip(valores, colors, labels) if v > 0]
    if nz:
        vals_nz, cols_nz, labs_nz = zip(*nz)
        ax2.pie(vals_nz, labels=labs_nz, colors=cols_nz,
                autopct='%1.1f%%', startangle=90,
                wedgeprops={'edgecolor': 'white', 'linewidth': 1.5},
                textprops={'fontsize': 12})
    ax2.set_title("Distribución porcentual")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "SS_exit_statistics.png"),
                dpi=150, bbox_inches='tight')
    plt.show()
    print("Estadísticas de salida guardadas en SS_exit_statistics.png")


def plot_exit_distribution(paths, exit_type, z_medium_start, z_medium_end,
                           title_prefix="Distribución de salida (Single Scattering)"):
    trans_pts = [p[-1, :2] for p, et in zip(paths, exit_type)
                 if et == 'transmitted']
    refl_pts  = [p[-1, :2] for p, et in zip(paths, exit_type)
                 if et == 'reflected']

    has_trans = len(trans_pts) > 0
    has_refl  = len(refl_pts) > 0

    if not has_trans and not has_refl:
        print("No hay fotones transmitidos ni reflejados.")
        return

    all_pts = []
    if has_trans:
        all_pts.append(np.array(trans_pts))
    if has_refl:
        all_pts.append(np.array(refl_pts))
    all_concat = np.vstack(all_pts)

    xy_range = all_concat.max() - all_concat.min()
    if xy_range >= 0.5:
        scale, unit_lbl = 1e-3, "km"
    elif xy_range >= 5e-4:
        scale, unit_lbl = 1.0, "m"
    else:
        scale, unit_lbl = 1e6, "µm"

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title_prefix, fontweight='bold')

    ax = axes[0]
    if has_refl:
        refl_arr = np.array(refl_pts) * scale
        h = ax.hexbin(refl_arr[:, 0], refl_arr[:, 1],
                      gridsize=40, cmap='hot', mincnt=1)
        plt.colorbar(h, ax=ax, label="Nº fotones")
    else:
        ax.text(0.5, 0.5, "Sin fotones reflejados", ha='center', va='center',
                transform=ax.transAxes)
    z_start_lbl = (f"{z_medium_start * scale:.1f}" if scale != 1e6
                   else f"{z_medium_start * scale:.0f}")
    ax.set_xlabel(f"x ({unit_lbl})")
    ax.set_ylabel(f"y ({unit_lbl})")
    ax.set_title(f"Reflejados — plano z = {z_start_lbl} {unit_lbl}")
    ax.set_aspect('equal')

    ax = axes[1]
    if has_trans:
        trans_arr = np.array(trans_pts) * scale
        h = ax.hexbin(trans_arr[:, 0], trans_arr[:, 1],
                      gridsize=40, cmap='hot', mincnt=1)
        plt.colorbar(h, ax=ax, label="Nº fotones")
    else:
        ax.text(0.5, 0.5, "Sin fotones transmitidos", ha='center', va='center',
                transform=ax.transAxes)
    z_end_lbl = (f"{z_medium_end * scale:.1f}" if scale != 1e6
                 else f"{z_medium_end * scale:.0f}")
    ax.set_xlabel(f"x ({unit_lbl})")
    ax.set_ylabel(f"y ({unit_lbl})")
    ax.set_title(f"Transmitidos — plano z = {z_end_lbl} {unit_lbl}")
    ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "SS_exit_distribution.png"),
                dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Distribución de salida guardada en SS_exit_distribution.png  "
          f"(ejes en {unit_lbl})")


def plot_polarization_maps(paths, exit_type, stokes_out,
                           z_medium_start, z_medium_end,
                           model_label="", title_prefix="Polarización"):
    for exit_label, exit_key, z_plane in [
        ("Transmitidos", "transmitted", z_medium_end),
        ("Reflejados",   "reflected",   z_medium_start),
    ]:
        mask = exit_type == exit_key
        n_exit = int(np.sum(mask))
        if n_exit < 10:
            print(f"  Pocos fotones {exit_label.lower()} ({n_exit}) "
                  f"— se omite mapa de polarización.")
            continue

        S = stokes_out[mask]
        I, Q, U, V = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
        safe_I = np.where(np.abs(I) > 1e-30, I, 1.0)
        dolp = np.sqrt(Q**2 + U**2) / safe_I
        aolp = 0.5 * np.arctan2(U, Q) * 180.0 / np.pi

        exit_pts = np.array([p[-1, :2] for p, et in zip(paths, exit_type)
                             if et == exit_key])

        xy_range = exit_pts.max() - exit_pts.min()
        if xy_range >= 0.5:
            scale, unit_lbl = 1e-3, "km"
        elif xy_range >= 5e-4:
            scale, unit_lbl = 1.0, "m"
        else:
            scale, unit_lbl = 1e6, "µm"

        pts = exit_pts * scale
        z_lbl = (f"{z_plane * scale:.1f}" if scale != 1e6
                 else f"{z_plane * scale:.0f}")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            f"Polarización (Single Scattering) — {exit_label} — "
            f"{model_label}\nplano z = {z_lbl} {unit_lbl}  "
            f"({n_exit} fotones)",
            fontweight='bold'
        )

        sc1 = ax1.scatter(pts[:, 0], pts[:, 1], c=dolp, cmap='inferno',
                          s=2, vmin=0, vmax=1, alpha=0.7)
        plt.colorbar(sc1, ax=ax1, label="DoLP")
        ax1.set_xlabel(f"x ({unit_lbl})")
        ax1.set_ylabel(f"y ({unit_lbl})")
        ax1.set_title("DoLP = √(Q² + U²) / I")
        ax1.set_aspect('equal')

        sc2 = ax2.scatter(pts[:, 0], pts[:, 1], c=aolp, cmap='hsv',
                          s=2, vmin=-90, vmax=90, alpha=0.7)
        plt.colorbar(sc2, ax=ax2, label="AoLP (°)")
        ax2.set_xlabel(f"x ({unit_lbl})")
        ax2.set_ylabel(f"y ({unit_lbl})")
        ax2.set_title("AoLP = ½·atan2(U, Q)")
        ax2.set_aspect('equal')

        plt.tight_layout()
        fname = f"SS_polarization_{exit_key}.png"
        plt.savefig(os.path.join(OUTPUT_DIR, fname),
                    dpi=150, bbox_inches='tight')
        plt.show()
        print(f"  Mapa de polarización ({exit_label}) guardado en {fname}")


def plot_stokes_histograms(exit_type, stokes_out, model_label=""):
    mask = exit_type == 'transmitted'
    n_t = int(np.sum(mask))
    if n_t < 10:
        print("  Pocos fotones transmitidos — se omite histograma de Stokes.")
        return

    S = stokes_out[mask]
    I = S[:, 0]
    safe_I = np.where(np.abs(I) > 1e-30, I, 1.0)
    QI = S[:, 1] / safe_I
    UI = S[:, 2] / safe_I
    VI = S[:, 3] / safe_I
    dolp = np.sqrt(QI**2 + UI**2)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Distribución de Stokes (Single Scattering) — Transmitidos — "
        f"{model_label}\n({n_t} fotones)",
        fontweight='bold'
    )

    for ax, data, label, color in [
        (axes[0, 0], QI,   "Q / I", "steelblue"),
        (axes[0, 1], UI,   "U / I", "darkorange"),
        (axes[1, 0], VI,   "V / I", "seagreen"),
        (axes[1, 1], dolp, "DoLP",  "crimson"),
    ]:
        ax.hist(data, bins=80, color=color, alpha=0.7,
                edgecolor='black', linewidth=0.3)
        ax.axvline(np.mean(data), color='black', lw=1.5, ls='--',
                   label=f"media = {np.mean(data):.4f}")
        ax.set_xlabel(label)
        ax.set_ylabel("Conteo")
        ax.set_title(label)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "SS_stokes_histograms.png"),
                dpi=150, bbox_inches='tight')
    plt.show()
    print("  Histogramas de Stokes guardados en SS_stokes_histograms.png")


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                           MAIN                                    ║
# ╚═══════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":

    print(f"Modelo seleccionado: {'RAYLEIGH' if USE_RAYLEIGH else 'MIE'}")
    print(f"Modo: SINGLE SCATTERING (máximo 1 evento por fotón)")
    print(f"Carpeta de salida: {OUTPUT_DIR}\n")

    if USE_RAYLEIGH:
        delta          = RAYLEIGH_DELTA
        z_source       = RAYLEIGH_Z_SOURCE
        z_medium_start = RAYLEIGH_Z_MEDIUM_START
        z_medium_end   = RAYLEIGH_Z_MEDIUM_END
        xy_limit       = RAYLEIGH_XY_LIMIT
        x_src          = RAYLEIGH_X_SRC
        y_src          = RAYLEIGH_Y_SRC

        z_scatter = (z_medium_start + z_medium_end) / 2.0

        print("=" * 52)
        print(f"  {'PARÁMETROS RAYLEIGH (SINGLE SCATTERING)':^50}")
        print("=" * 52)
        print(f"  Gas                  : {RAYLEIGH_GAS_NAME}")
        print(f"  Factor depol. δ      : {delta}")
        print(f"  Espesor de la capa   : "
              f"{(z_medium_end-z_medium_start)/1000:.0f} km")
        print(f"  Punto de scattering  : z = {z_scatter/1000:.1f} km "
              f"(mitad del medio)")
        print("=" * 52)

        results = run_single_scattering(
            use_rayleigh   = True,
            delta          = delta,
            z_medium_start = z_medium_start,
            z_medium_end   = z_medium_end,
            xy_limit       = xy_limit,
            x_source       = x_src,
            y_source       = y_src,
            z_source       = z_source,
            n_photons      = RAYLEIGH_N_PHOTONS,
            seed           = RAYLEIGH_SEED,
            Ntheta         = RAYLEIGH_NTHETA,
        )
        model_label = "Rayleigh"
        subtitle    = f"{RAYLEIGH_GAS_NAME}  (δ = {delta})"

    else:
        radius     = MIE_RADIUS
        wavelength = MIE_WAVELENGTH
        m          = MIE_M
        z_source       = MIE_Z_SOURCE
        z_medium_start = MIE_Z_MEDIUM_START
        z_medium_end   = MIE_Z_MEDIUM_END
        xy_limit       = MIE_XY_LIMIT
        x_src          = MIE_X_SRC
        y_src          = MIE_Y_SRC

        z_scatter = (z_medium_start + z_medium_end) / 2.0

        print("=" * 52)
        print(f"  {'PARÁMETROS MIE (SINGLE SCATTERING)':^50}")
        print("=" * 52)
        print(f"  Radio de partícula   : {radius*1e6:.2f} µm")
        print(f"  Longitud de onda     : {wavelength*1e9:.0f} nm")
        print(f"  Índice de refracción : {m.real:.3f} + {m.imag:.4f}j")
        print(f"  Espesor de la capa   : "
              f"{(z_medium_end-z_medium_start)/1000:.0f} km")
        print(f"  Punto de scattering  : z = {z_scatter/1000:.1f} km "
              f"(mitad del medio)")
        print("=" * 52)

        results = run_single_scattering(
            use_rayleigh   = False,
            radius         = radius,
            wavelength     = wavelength,
            m              = m,
            z_medium_start = z_medium_start,
            z_medium_end   = z_medium_end,
            xy_limit       = xy_limit,
            x_source       = x_src,
            y_source       = y_src,
            z_source       = z_source,
            n_photons      = MIE_N_PHOTONS,
            seed           = MIE_SEED,
            Ntheta         = MIE_NTHETA,
        )
        model_label = "Mie"
        subtitle    = (f"r = {radius*1e6:.2f} µm,  "
                       f"λ = {wavelength*1e9:.0f} nm,  "
                       f"m = {m.real:.3f}+{m.imag:.4f}j")

    (paths, exit_type, stats,
     theta_grid, P_grid, pdf_grid, cdf_grid, stokes_out) = results

    # ── Plots ──────────────────────────────────────────────────────
    plot_distributions(theta_grid, P_grid, pdf_grid, cdf_grid,
                       model_label=model_label, subtitle=subtitle)

    plot_3d_trajectories(paths, exit_type,
                         z_source,
                         z_medium_start if USE_RAYLEIGH else z_medium_start,
                         z_medium_end   if USE_RAYLEIGH else z_medium_end,
                         title=f"Single Scattering — {model_label}\n{subtitle}",
                         max_paths_to_plot=500)

    plot_exit_statistics(stats, stats["n_photons"])

    plot_exit_distribution(paths, exit_type,
                           z_medium_start if USE_RAYLEIGH else z_medium_start,
                           z_medium_end   if USE_RAYLEIGH else z_medium_end)

    plot_polarization_maps(paths, exit_type, stokes_out,
                           z_medium_start if USE_RAYLEIGH else z_medium_start,
                           z_medium_end   if USE_RAYLEIGH else z_medium_end,
                           model_label=model_label)

    plot_stokes_histograms(exit_type, stokes_out, model_label=model_label)

    print(f"\nTodos los resultados guardados en: {OUTPUT_DIR}")
