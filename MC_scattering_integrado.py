import numpy as np
import matplotlib.pyplot as plt
import os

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
USE_RAYLEIGH = True   # True → Rayleigh,  False → Mie

# ═════════════════════════════════════════════════════════════════════
#  PARÁMETROS — RAYLEIGH  (usados solo si USE_RAYLEIGH = True)
# ═════════════════════════════════════════════════════════════════════
# Gas: aire seco  (δ = 0.0279)
# Rayleigh scattering molecular en la atmósfera.
# Coeficiente de scattering Rayleigh a 550 nm:
#   µ_s ≈ 1.2×10⁻² km⁻¹  →  mfp ≈ 83 km
# Para una capa atmosférica de ~10 km:
#   τ = L / mfp ≈ 0.12  (ópticamente delgado, como se espera)
# Se puede subir τ bajando mfp para ver más scattering.
RAYLEIGH_GAS_NAME      = "Dry Air"
RAYLEIGH_DELTA         = 0.0279          # factor de depolarización
RAYLEIGH_Z_SOURCE      = -5000.0         # fuente 5 km antes de la capa [m]
RAYLEIGH_Z_MEDIUM_START =     0.0        # inicio de la capa [m]
RAYLEIGH_Z_MEDIUM_END  = 10000.0         # fin de la capa (10 km) [m]
RAYLEIGH_MFP           =  2000.0         # mean free path ≈ 2 km [m]
RAYLEIGH_XY_LIMIT      = 10000.0         # dominio lateral ±10 km [m]
RAYLEIGH_X_SRC         = np.linspace(-2000.0, 2000.0, 5)  # grid fuente
RAYLEIGH_Y_SRC         = np.linspace(-2000.0, 2000.0, 5)
RAYLEIGH_N_PHOTONS     = 25000
RAYLEIGH_MAX_SCATTERS  = 30
RAYLEIGH_SEED          = 0
RAYLEIGH_NTHETA        = 2000

# ═════════════════════════════════════════════════════════════════════
#  PARÁMETROS — MIE  (usados solo si USE_RAYLEIGH = False)
# ═════════════════════════════════════════════════════════════════════
# Aerosol urbano típico.
# Radio de partícula, longitud de onda e índice de refracción complejo.
MIE_RADIUS             = 0.5e-6          # radio de la partícula [m]
MIE_WAVELENGTH         = 550e-9          # longitud de onda [m]
MIE_M                  = 1.45 + 0.000j   # índice de refracción complejo
MIE_Z_SOURCE           = -5000.0         # fuente 5 km antes de la capa [m]
MIE_Z_MEDIUM_START     =     0.0         # inicio de la capa [m]
MIE_Z_MEDIUM_END       = 10000.0         # fin de la capa (10 km) [m]
MIE_MFP                =  5000.0         # mean free path ≈ 2 km [m]
MIE_XY_LIMIT           = 10000.0         # dominio lateral ±10 km [m]
MIE_X_SRC              = np.linspace(-2000.0, 2000.0, 5)  # grid fuente
MIE_Y_SRC              = np.linspace(-2000.0, 2000.0, 5)
MIE_N_PHOTONS          = 25000
MIE_MAX_SCATTERS       = 500
MIE_SEED               = 0
MIE_NTHETA             = 2000

# Directorio de salida
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "MC_integrado_results")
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
    """
    Calcula la matriz de Mueller 4×4 de Mie en un grid angular.

    Elementos para esferas homogéneas:
        S₁₁ = ½(|S₂|² + |S₁|²)
        S₁₂ = ½(|S₂|² - |S₁|²)
        S₂₂ = S₁₁  (esferas)
        S₃₃ = Re(S₂·S₁*)
        S₃₄ = Im(S₂·S₁*)

    Retorna (theta_grid, mueller_grid) donde mueller_grid tiene shape (4, 4, Ntheta).
    """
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
        M[1, 0, i] = s12      # simétrica
        M[1, 1, i] = s11      # S₂₂ = S₁₁ para esferas
        M[2, 2, i] = s33
        M[2, 3, i] = s34
        M[3, 2, i] = -s34     # antisimétrica
        M[3, 3, i] = s33

    return theta, M


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                  PARTE 2: FÍSICA — RAYLEIGH                      ║
# ╚═══════════════════════════════════════════════════════════════════╝

def rayleigh_phase_matrix(Theta, delta):
    """
    Matriz de fase de Rayleigh con depolarización.

        P_r(Θ) = [3(1-δ) / 4(1+δ/2)] · M(Θ, δ)

    Retorna array (4, 4, N_theta).
    """
    c2 = np.cos(Theta)**2
    c  = np.cos(Theta)
    N  = len(Theta)

    prefactor = (3.0 * (1.0 - delta)) / (4.0 * (1.0 + delta / 2.0))

    P = np.zeros((4, 4, N))
    P[0, 0] = c2 + 1.0 + 2.0*delta / (1.0 - delta)   # a₁  (= I)
    P[0, 1] = c2 - 1.0                                 # Q
    P[1, 0] = c2 - 1.0                                 # Q (simétrico)
    P[1, 1] = c2 + 1.0                                 # diag
    P[2, 2] = 2.0 * c                                  # U
    P[3, 3] = 2.0 * ((1.0 - 3.0*delta) / (1.0 - delta)) * c  # V

    P *= prefactor
    return P


def rayleigh_phase_function(delta, Ntheta=2000):
    """
    Wrapper que retorna (theta, P_normalized, pdf) en el mismo formato
    que mie_phase_function, para uso directo en el Monte Carlo.

    P_normalized = a₁(Θ) / (4π · integral)   tal que  ∫4π P dΩ = 1
    pdf          = 2π · P · sinΘ              tal que  ∫₀^π pdf dΘ = 1
    """
    theta = np.linspace(0, np.pi, Ntheta)
    Pmat  = rayleigh_phase_matrix(theta, delta)
    a1    = Pmat[0, 0]   # función de fase

    # Normalizar: ∫₀^π a₁(Θ) sinΘ dΘ × 2π  =  integral total
    integral = np.trapezoid(a1 * np.sin(theta), theta) * 2*np.pi
    P_norm   = a1 / integral
    pdf      = 2*np.pi * P_norm * np.sin(theta)

    return theta, P_norm, pdf


# ╔═══════════════════════════════════════════════════════════════════╗
# ║        PARTE 2b: POLARIZACIÓN — ROTACIONES DE STOKES             ║
# ╚═══════════════════════════════════════════════════════════════════╝

def stokes_rotation_matrix(phi):
    """
    Matriz de rotación del vector de Stokes por ángulo φ.

        L(φ) = [[1,    0,       0,    0],
                 [0,  cos2φ,  sin2φ,  0],
                 [0, -sin2φ,  cos2φ,  0],
                 [0,    0,       0,    1]]

    phi: array (N,) de ángulos.
    Retorna: array (N, 4, 4).
    """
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
    """
    Inicializa la base de polarización (e_perp, e_par) ortogonal a direction.
    e_perp ⊥ direction,  e_par = direction × e_perp.

    direction: (N, 3) array de direcciones unitarias.
    Retorna: e_perp (N, 3), e_par (N, 3).
    """
    N = direction.shape[0]
    dx, dy, dz = direction[:, 0], direction[:, 1], direction[:, 2]

    # Elegir vector auxiliar no paralelo a direction
    parallel_z = np.abs(dz) > 0.9999
    aux_x = np.where(parallel_z, 0.0, 0.0)
    aux_y = np.where(parallel_z, 1.0, 0.0)
    aux_z = np.where(parallel_z, 0.0, 1.0)

    # e_perp = direction × aux  (normalizado)
    ex = dy * aux_z - dz * aux_y
    ey = dz * aux_x - dx * aux_z
    ez = dx * aux_y - dy * aux_x
    norm = np.sqrt(ex**2 + ey**2 + ez**2)
    norm = np.where(norm < 1e-15, 1.0, norm)
    ex /= norm;  ey /= norm;  ez /= norm
    e_perp = np.stack([ex, ey, ez], axis=1)

    # e_par = direction × e_perp
    px = dy * ez - dz * ey
    py = dz * ex - dx * ez
    pz = dx * ey - dy * ex
    e_par = np.stack([px, py, pz], axis=1)

    return e_perp, e_par


def apply_mueller_scattering(stokes, direction, e_perp, e_par,
                             theta_s, phi_s, mueller_grid, theta_grid):
    """
    Aplica un evento de scattering completo con polarización:
      1. Calcula la nueva dirección
      2. Determina el plano de scattering
      3. Rota Stokes al plano de scattering (L(φ₁))
      4. Aplica la matriz de fase M(θ)
      5. Rota Stokes al nuevo plano de referencia (L(φ₂))
      6. Actualiza la base de polarización

    Parámetros:
        stokes:       (N, 4) vector de Stokes
        direction:    (N, 3) dirección actual
        e_perp:       (N, 3) vector perp. de la base de polarización
        e_par:        (N, 3) vector par. de la base de polarización
        theta_s:      (N,) ángulo de scattering muestreado
        phi_s:        (N,) ángulo azimutal muestreado (en frame local)
        mueller_grid: (4, 4, Ntheta) matriz de Mueller pre-computada
        theta_grid:   (Ntheta,) grid angular correspondiente

    Retorna: stokes_new, direction_new, e_perp_new, e_par_new
    """
    N = len(theta_s)

    # ── 1. Nueva dirección (misma lógica que rotate_direction) ────
    dx, dy, dz = direction[:, 0], direction[:, 1], direction[:, 2]
    sin_t = np.sin(theta_s);  cos_t = np.cos(theta_s)
    sin_p = np.sin(phi_s);    cos_p = np.cos(phi_s)

    # Base local (u, v) perpendicular a d — usa e_perp y e_par actuales
    ux, uy, uz = e_perp[:, 0], e_perp[:, 1], e_perp[:, 2]
    vx, vy, vz = e_par[:, 0],  e_par[:, 1],  e_par[:, 2]

    # Nueva dirección en frame local
    nx = sin_t * cos_p * ux + sin_t * sin_p * vx + cos_t * dx
    ny = sin_t * cos_p * uy + sin_t * sin_p * vy + cos_t * dy
    nz = sin_t * cos_p * uz + sin_t * sin_p * vz + cos_t * dz
    norm_n = np.sqrt(nx**2 + ny**2 + nz**2)
    norm_n = np.where(norm_n < 1e-15, 1.0, norm_n)
    nx /= norm_n;  ny /= norm_n;  nz /= norm_n
    d_new = np.stack([nx, ny, nz], axis=1)

    # ── 2. Plano de scattering ────────────────────────────────────
    # El plano de scattering está definido por d_old × d_new.
    # La normal al plano de scattering es: n_scat = d_old × d_new
    # El vector perpendicular en el plano de scattering es e_perp_scat.
    #
    # Para el caso especial de forward/backward scattering (θ≈0 o π),
    # el plano de scattering está indefinido → φ₁ = 0 (no rotar).
    cross_x = dy * nz - dz * ny
    cross_y = dz * nx - dx * nz
    cross_z = dx * ny - dy * nx
    cross_norm = np.sqrt(cross_x**2 + cross_y**2 + cross_z**2)

    # Normal al plano de scattering (normalizada)
    safe_norm = np.where(cross_norm < 1e-12, 1.0, cross_norm)
    n_scat_x = cross_x / safe_norm
    n_scat_y = cross_y / safe_norm
    n_scat_z = cross_z / safe_norm

    # e_perp en el plano de scattering: perpendicular a d_old y en el plano de scattering
    # e_perp_scat = n_scat × d_old (normalizado)
    # Pero más simple: e_perp_scat = n_scat (la normal al plano de scattering
    # ES la dirección perpendicular al plano de scattering, que define la
    # polarización perpendicular).
    # En la convención estándar, e_perp_scat es perpendicular al plano de scattering.
    e_perp_scat = np.stack([n_scat_x, n_scat_y, n_scat_z], axis=1)

    # ── 3. Ángulo φ₁: de la base actual al plano de scattering ───
    # cos(φ₁) = e_perp · e_perp_scat
    # sin(φ₁) = e_par  · e_perp_scat  (con signo)
    cos_phi1 = np.sum(e_perp * e_perp_scat, axis=1)
    sin_phi1 = np.sum(e_par  * e_perp_scat, axis=1)
    phi1 = np.arctan2(sin_phi1, cos_phi1)

    # Para forward/backward (plano indefinido), no rotar
    is_degenerate = cross_norm < 1e-12
    phi1 = np.where(is_degenerate, 0.0, phi1)

    # ── 4. Rotar Stokes al plano de scattering: S' = L(φ₁) · S ──
    L1 = stokes_rotation_matrix(phi1)  # (N, 4, 4)
    stokes_rot = np.einsum('nij,nj->ni', L1, stokes)  # (N, 4)

    # ── 5. Interpolar la matriz de Mueller para cada θ muestreado ─
    M_interp = np.zeros((N, 4, 4))
    for i in range(4):
        for j in range(4):
            M_interp[:, i, j] = np.interp(theta_s, theta_grid, mueller_grid[i, j])

    # Aplicar: S'' = M(θ) · S'
    stokes_scat = np.einsum('nij,nj->ni', M_interp, stokes_rot)  # (N, 4)

    # ── 6. Renormalizar para conservar energía (peso estadístico) ─
    I_old = stokes[:, 0].copy()
    I_new = stokes_scat[:, 0]
    safe_I = np.where(np.abs(I_new) < 1e-30, 1.0, I_new)
    scale_factor = I_old / safe_I
    stokes_scat *= scale_factor[:, np.newaxis]

    # ── 7. Nueva base de polarización ─────────────────────────────
    # e_perp_new = perpendicular al plano de scattering (misma normal)
    # pero referida a d_new.
    # e_perp_new ya es e_perp_scat (perpendicular al plano de scattering,
    # y también perpendicular a d_new porque el plano contiene d_new).
    # e_par_new = d_new × e_perp_new

    # Para el caso degenerado, mantener la base rotada por phi_s
    e_perp_new = np.where(is_degenerate[:, np.newaxis],
                          # Forward/backward: rotar la base por phi_s
                          (np.cos(phi_s)[:, np.newaxis] * e_perp +
                           np.sin(phi_s)[:, np.newaxis] * e_par),
                          e_perp_scat)

    # Asegurar ortogonalidad con d_new usando Gram-Schmidt
    dot_dn = np.sum(e_perp_new * d_new, axis=1)
    e_perp_new = e_perp_new - dot_dn[:, np.newaxis] * d_new
    norm_ep = np.sqrt(np.sum(e_perp_new**2, axis=1))
    norm_ep = np.where(norm_ep < 1e-15, 1.0, norm_ep)
    e_perp_new /= norm_ep[:, np.newaxis]

    # e_par_new = d_new × e_perp_new
    e_par_new = np.cross(d_new, e_perp_new)

    return stokes_scat, d_new, e_perp_new, e_par_new


# ╔═══════════════════════════════════════════════════════════════════╗
# ║          PARTE 3: MONTE CARLO — MULTIPLE SCATTERING              ║
# ╚═══════════════════════════════════════════════════════════════════╝

def build_cdf(theta_grid, pdf_grid):
    """
    CDF discreta por integración trapezoidal acumulada.
    Retorna (cdf, sampler) donde sampler(U) da θ por inversión.
    """
    cdf = np.zeros_like(pdf_grid)
    for i in range(1, len(theta_grid)):
        cdf[i] = cdf[i-1] + 0.5*(pdf_grid[i-1] + pdf_grid[i])*(theta_grid[i] - theta_grid[i-1])
    cdf /= cdf[-1]

    def sampler(U):
        return np.interp(U, cdf, theta_grid)

    return cdf, sampler


def run_monte_carlo(
    # ── Parámetros Mie (ignorados si use_rayleigh=True) ──
    radius         = 0.3e-6,
    wavelength     = 550e-9,
    m              = 1.45 + 0.005j,
    n_medium_opt   = 1.0,
    # ── Parámetros Rayleigh (ignorados si use_rayleigh=False) ──
    use_rayleigh   = False,
    delta          = 0.0279,
    # ── Geometría del medio ──
    z_medium_start = 0.0,
    z_medium_end   = 500e-6,
    mfp            = 50e-6,
    xy_limit       = None,
    x_source       = None,
    y_source       = None,
    z_source       = -100e-6,
    # ── Control MC ──
    n_photons      = None,
    max_scatters   = 500,
    seed           = 42,
    Ntheta         = 2000,
):
    """
    Simulación Monte Carlo polarizada de multiple scattering.
    Cada fotón transporta su vector de Stokes (I, Q, U, V) y una base
    de polarización (e_perp, e_par). En cada scattering se aplican las
    rotaciones geométricas y la matriz de Mueller/fase completa.
    """
    rng = np.random.default_rng(seed)

    # ── 1. Phase function y matriz de Mueller ─────────────────────
    if use_rayleigh:
        print(f"Calculando phase function de Rayleigh (δ = {delta})...", flush=True)
        theta_grid, P_grid, pdf_grid = rayleigh_phase_function(delta, Ntheta)
        mueller_grid = rayleigh_phase_matrix(theta_grid, delta)  # (4, 4, Ntheta)
    else:
        print("Calculando phase function de Mie...", flush=True)
        theta_grid, P_grid, pdf_grid = mie_phase_function(
            radius, wavelength, m, n_medium=n_medium_opt, Ntheta=Ntheta
        )
        _, mueller_grid = mie_mueller_matrix_grid(
            radius, wavelength, m, n_medium=n_medium_opt, Ntheta=Ntheta
        )

    cdf_grid, sample_theta = build_cdf(theta_grid, pdf_grid)
    g = float(np.trapezoid(np.cos(theta_grid)*pdf_grid, theta_grid))
    print(f"  Ntheta={Ntheta}, g (factor de asimetría) ≈ {g:.4f}")

    # ── 2. Posiciones iniciales ──────────────────────────────────────
    if x_source is None:
        x_source = np.linspace(-50e-6, 50e-6, 5)
    if y_source is None:
        y_source = np.linspace(-50e-6, 50e-6, 5)

    XX, YY = np.meshgrid(x_source, y_source)
    pos0_x = XX.ravel();  pos0_y = YY.ravel()
    N_grid = len(pos0_x)

    if n_photons is None:
        n_photons = N_grid
    else:
        idx    = np.arange(n_photons) % N_grid
        pos0_x = pos0_x[idx]
        pos0_y = pos0_y[idx]

    print(f"Simulando {n_photons} fotones (polarizado)...", flush=True)

    # ── 3. Inicializar ───────────────────────────────────────────────
    pos = np.zeros((n_photons, 3))
    pos[:, 0] = pos0_x;  pos[:, 1] = pos0_y;  pos[:, 2] = z_source

    direction = np.zeros((n_photons, 3))
    direction[:, 2] = 1.0

    # Vector de Stokes: luz no polarizada (I=1, Q=0, U=0, V=0)
    stokes = np.zeros((n_photons, 4))
    stokes[:, 0] = 1.0

    # Base de polarización ortogonal a la dirección
    e_perp, e_par = init_polarization_basis(direction)

    paths     = [[pos[i].copy()] for i in range(n_photons)]
    active    = np.ones(n_photons, dtype=bool)
    exit_type = np.full(n_photons, 'active', dtype=object)

    # Stokes de salida (se guarda al salir del medio)
    stokes_out = np.zeros((n_photons, 4))

    # ── 4. Espacio libre → z_medium_start ────────────────────────────
    pos[:, 2] += (z_medium_start - z_source)
    for i in range(n_photons):
        paths[i].append(pos[i].copy())

    # ── 5. Múltiple scattering ───────────────────────────────────────
    n_scatter_events = np.zeros(n_photons, dtype=int)

    for _ in range(max_scatters):
        if not np.any(active):
            break

        idx_active = np.where(active)[0]
        n_act      = len(idx_active)

        U_path    = np.clip(rng.uniform(0.0, 1.0, n_act), 1e-15, 1.0)
        free_path = -mfp * np.log(U_path)

        d_act = direction[idx_active]
        p_act = pos[idx_active]
        p_new = p_act + free_path[:, np.newaxis] * d_act

        out_front = p_new[:, 2] >  z_medium_end
        out_back  = p_new[:, 2] <  z_medium_start
        if xy_limit is not None:
            out_lat = (np.abs(p_new[:, 0]) > xy_limit) | (np.abs(p_new[:, 1]) > xy_limit)
        else:
            out_lat = np.zeros(n_act, dtype=bool)

        exiting  = out_front | out_back | out_lat
        still_in = ~exiting

        if np.any(exiting):
            ex_local = np.where(exiting)[0]
            ex_idx   = idx_active[ex_local]
            d_ex     = direction[ex_idx]
            p_ex     = pos[ex_idx]
            fp_ex    = free_path[ex_local]

            dz         = d_ex[:, 2]
            nonzero_dz = np.abs(dz) > 1e-15

            t_front = np.where(nonzero_dz & (dz > 0),
                               (z_medium_end   - p_ex[:, 2]) / np.where(nonzero_dz, dz, 1.0),
                               np.inf)
            t_back  = np.where(nonzero_dz & (dz < 0),
                               (z_medium_start - p_ex[:, 2]) / np.where(nonzero_dz, dz, 1.0),
                               np.inf)

            if xy_limit is not None:
                def t_wall(pos_c, dir_c, lim):
                    nz_d = np.abs(dir_c) > 1e-15
                    tp = np.where(nz_d, ( lim - pos_c) / np.where(nz_d, dir_c, 1.0), np.inf)
                    tn = np.where(nz_d, (-lim - pos_c) / np.where(nz_d, dir_c, 1.0), np.inf)
                    tp = np.where(tp > 0, tp, np.inf)
                    tn = np.where(tn > 0, tn, np.inf)
                    return np.minimum(tp, tn)
                t_lat = np.minimum(t_wall(p_ex[:, 0], d_ex[:, 0], xy_limit),
                                   t_wall(p_ex[:, 1], d_ex[:, 1], xy_limit))
            else:
                t_lat = np.full(len(ex_idx), np.inf)

            t_exit = np.minimum(np.minimum(t_front, t_back), t_lat)
            t_exit = np.minimum(t_exit, fp_ex)

            p_exit = p_ex + t_exit[:, np.newaxis] * d_ex
            pos[ex_idx]    = p_exit
            active[ex_idx] = False

            # Guardar Stokes de salida
            stokes_out[ex_idx] = stokes[ex_idx]

            for li, gi in enumerate(ex_idx):
                z_f = p_exit[li, 2]
                if abs(z_f - z_medium_end) < abs(z_f - z_medium_start) or z_f >= z_medium_end - 1e-12:
                    exit_type[gi] = 'transmitted'
                elif z_f <= z_medium_start + 1e-12:
                    exit_type[gi] = 'reflected'
                else:
                    exit_type[gi] = 'lateral'
                paths[gi].append(p_exit[li].copy())

        if np.any(still_in):
            in_idx = idx_active[still_in]
            pos[in_idx] = p_new[still_in]

            for gi, p_i in zip(in_idx, p_new[still_in]):
                paths[gi].append(p_i.copy())

            n_in    = len(in_idx)
            theta_s = sample_theta(np.clip(rng.uniform(0.0, 1.0, n_in), 1e-15, 1.0))
            phi_s   = rng.uniform(0.0, 2*np.pi, n_in)

            # Aplicar scattering con polarización completa
            s_new, d_new, ep_new, epar_new = apply_mueller_scattering(
                stokes[in_idx], direction[in_idx],
                e_perp[in_idx], e_par[in_idx],
                theta_s, phi_s,
                mueller_grid, theta_grid
            )
            stokes[in_idx]    = s_new
            direction[in_idx] = d_new
            e_perp[in_idx]    = ep_new
            e_par[in_idx]     = epar_new
            n_scatter_events[in_idx] += 1

    # ── 6. Estadísticas ──────────────────────────────────────────────
    n_trans = int(np.sum(exit_type == 'transmitted'))
    n_refl  = int(np.sum(exit_type == 'reflected'))
    n_lat   = int(np.sum(exit_type == 'lateral'))

    stats = {
        "n_photons"                    : n_photons,
        "esp_adelante (salida frontal)" : n_trans,
        "esp_atras   (retorno)"        : n_refl,
        "lateral     (escape XY)"      : n_lat,
        "mean_scatters_per_photon"     : float(np.mean(n_scatter_events)),
    }

    # Estadísticas de polarización para esp. hacia adelante
    if n_trans > 0:
        mask_t = exit_type == 'transmitted'
        S_t = stokes_out[mask_t]
        I_t, Q_t, U_t, V_t = S_t[:, 0], S_t[:, 1], S_t[:, 2], S_t[:, 3]
        dolp_t = np.sqrt(Q_t**2 + U_t**2) / np.where(np.abs(I_t) > 1e-30, I_t, 1.0)
        stats["DoLP_mean_transmitted"] = float(np.mean(dolp_t))
        stats["Q/I_mean_transmitted"]  = float(np.mean(Q_t / np.where(np.abs(I_t) > 1e-30, I_t, 1.0)))
        stats["U/I_mean_transmitted"]  = float(np.mean(U_t / np.where(np.abs(I_t) > 1e-30, I_t, 1.0)))
        stats["V/I_mean_transmitted"]  = float(np.mean(V_t / np.where(np.abs(I_t) > 1e-30, I_t, 1.0)))

    print(f"\n  {'─'*44}")
    print(f"  {'ESTADÍSTICAS DE SALIDA':^44}")
    print(f"  {'─'*44}")
    print(f"  Esp. adelante (cara frontal z_end)  : {n_trans:5d}  ({100*n_trans/n_photons:.1f}%)")
    print(f"  Esp. atrás    (retorno  z_start)    : {n_refl:5d}  ({100*n_refl/n_photons:.1f}%)")
    print(f"  Laterales     (escape XY)           : {n_lat:5d}  ({100*n_lat/n_photons:.1f}%)")
    print(f"  Scatterings promedio por fotón      : {stats['mean_scatters_per_photon']:.2f}")
    if n_trans > 0:
        print(f"  DoLP medio (esp. adelante)          : {stats['DoLP_mean_transmitted']:.4f}")
        print(f"  ⟨Q/I⟩ esp. adelante                 : {stats['Q/I_mean_transmitted']:.4f}")
        print(f"  ⟨U/I⟩ esp. adelante                 : {stats['U/I_mean_transmitted']:.4f}")
        print(f"  ⟨V/I⟩ esp. adelante                 : {stats['V/I_mean_transmitted']:.4f}")
    print(f"  {'─'*44}")

    paths_np = [np.array(p) for p in paths]
    return paths_np, exit_type, stats, theta_grid, P_grid, pdf_grid, cdf_grid, stokes_out, direction, n_scatter_events


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                     PARTE 4: PLOTS                                ║
# ╚═══════════════════════════════════════════════════════════════════╝

def plot_distributions(theta_grid, P_grid, pdf_grid, cdf_grid,
                       model_label="Mie", subtitle=""):
    """
    3 paneles: Phase function (polar) + PDF + CDF.
    La phase function se muestra en coordenadas polares.
    """
    theta_deg = theta_grid * 180 / np.pi
    g = float(np.trapezoid(np.cos(theta_grid)*pdf_grid, theta_grid))

    fig = plt.figure(figsize=(24, 7))
    fig.suptitle(
        f"Distribuciones angulares — {model_label}\n{subtitle}",
        fontweight='bold'
    )

    # ── Panel 1: Phase function en coordenadas polares (0°–360°) ────
    ax_polar = fig.add_subplot(1, 3, 1, projection='polar')
    P_rel = P_grid / P_grid.max()
    # Construir curva completa 0→2π por simetría azimutal: espejo de [0,π] en [π,2π]
    theta_full = np.concatenate([theta_grid, 2*np.pi - theta_grid[::-1]])
    P_full     = np.concatenate([P_rel, P_rel[::-1]])
    if model_label == "Rayleigh":
        ax_polar.plot(theta_full, P_full, color='steelblue', linewidth=1.8)
        scale_lbl = "lineal"
    else:
        ax_polar.semilogy(theta_full, P_full, color='steelblue', linewidth=1.8)
        scale_lbl = "log"
    ax_polar.fill_between(theta_full, P_full, alpha=0.15, color='steelblue')
    ax_polar.set_theta_zero_location('N')   # 0° arriba (forward)
    ax_polar.set_theta_direction(-1)        # sentido horario
    ax_polar.set_title(f"Funcion de fase — {model_label}\n(escala {scale_lbl})", pad=20)

    # ── Panel 2: PDF ─────────────────────────────────────────────────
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

    # ── Panel 3: CDF ─────────────────────────────────────────────────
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
                         title="Monte Carlo — Multiple Scattering",
                         max_paths_to_plot=None,
                         alpha=0.55, lw=0.8):
    from matplotlib.patches import Patch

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
        'transmitted': ('mediumseagreen', 'Esp. hacia adelante'),
        'reflected'  : ('tomato',         'Esp. hacia atrás'),
        'lateral'    : ('darkorange',      'Lateral (escape XY)'),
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
    # Leyenda de tipo de salida con líneas gruesas para visibilidad
    from matplotlib.lines import Line2D
    exit_handles = []
    for key in ['transmitted', 'reflected', 'lateral']:
        if color_map[key][1] in plotted:
            col, lbl = color_map[key]
            exit_handles.append(Line2D([0], [0], color=col, linewidth=4.0, label=lbl))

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
    plt.savefig(os.path.join(OUTPUT_DIR, "MC_trajectories_3D.png"),
                dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Plot 3-D guardado en MC_trajectories_3D.png  (ejes en {unit_lbl})")


def plot_exit_statistics(stats, n_photons):
    labels  = ['Esp. hacia\nadelante', 'Esp. hacia\natrás',
               'Lateral\n(escape XY)']
    keys    = ['esp_adelante (salida frontal)', 'esp_atras   (retorno)',
               'lateral     (escape XY)']
    colors  = ['mediumseagreen', 'tomato', 'darkorange']
    valores = [stats.get(k, 0) for k in keys]
    porcs   = [100*v/n_photons for v in valores]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"Estadísticas de salida — {n_photons} fotones",
                 fontweight='bold')

    bars = ax1.bar(labels, valores, color=colors, edgecolor='black',
                   linewidth=0.7, alpha=0.85)
    for bar, v, p in zip(bars, valores, porcs):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + max(valores)*0.01,
                 f'{v}  ({p:.1f}%)', ha='center', va='bottom', fontsize=12)
    ax1.set_ylabel("Número de fotones")
    ax1.set_title("Conteo por tipo de salida")
    ax1.set_ylim(0, max(valores)*1.25)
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
    plt.savefig(os.path.join(OUTPUT_DIR, "MC_exit_statistics.png"),
                dpi=150, bbox_inches='tight')
    plt.show()
    print("Estadísticas de salida guardadas en MC_exit_statistics.png")


def plot_exit_distribution(paths, exit_type, z_medium_start, z_medium_end,
                           n_scatter_events=None,
                           title_prefix="Distribución de salida"):
    """
    Distribución espacial de los fotones en dos (o tres) planos XY:
      - z = z_medium_start  (fotones esparcidos hacia atrás)
      - z = z_medium_end    (fotones esparcidos hacia adelante — todos)
      - z = z_medium_end    (solo los que tuvieron ≥1 evento de scattering)
    """
    trans_mask = np.array([et == 'transmitted' for et in exit_type])
    refl_mask  = np.array([et == 'reflected'   for et in exit_type])

    trans_pts = [p[-1, :2] for p, m in zip(paths, trans_mask) if m]
    refl_pts  = [p[-1, :2] for p, m in zip(paths, refl_mask)  if m]

    # Filtro: esp. adelante excluyendo haces sin scattering
    if n_scatter_events is not None:
        scat_mask = trans_mask & (n_scatter_events > 0)
        trans_scat_pts = [p[-1, :2] for p, m in zip(paths, scat_mask) if m]
    else:
        trans_scat_pts = []

    has_trans = len(trans_pts) > 0
    has_refl  = len(refl_pts) > 0
    has_scat  = len(trans_scat_pts) > 0
    n_cols = 3 if has_scat else 2

    if not has_trans and not has_refl:
        print("No hay fotones esparcidos hacia adelante ni hacia atrás.")
        return

    # Determinar escala usando todos los puntos disponibles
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

    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 6))
    if n_cols == 2:
        axes = list(axes)
    fig.suptitle(title_prefix, fontweight='bold')

    # ── Panel 1: Esp. hacia atrás en z = z_medium_start ──────────────
    ax = axes[0]
    if has_refl:
        refl_arr = np.array(refl_pts) * scale
        h = ax.hexbin(refl_arr[:, 0], refl_arr[:, 1],
                      gridsize=40, cmap='hot', mincnt=1)
        plt.colorbar(h, ax=ax, label="Nº fotones")
    else:
        ax.text(0.5, 0.5, "Sin fotones esp. hacia atrás", ha='center', va='center',
                transform=ax.transAxes)
    z_start_lbl = f"{z_medium_start * scale:.1f}" if scale != 1e6 else f"{z_medium_start * scale:.0f}"
    ax.set_xlabel(f"x ({unit_lbl})")
    ax.set_ylabel(f"y ({unit_lbl})")
    ax.set_title(f"Esp. hacia atrás — plano z = {z_start_lbl} {unit_lbl}")
    ax.set_aspect('equal')

    # ── Panel 2: Esp. hacia adelante (todos) en z = z_medium_end ─────
    ax = axes[1]
    if has_trans:
        trans_arr = np.array(trans_pts) * scale
        h = ax.hexbin(trans_arr[:, 0], trans_arr[:, 1],
                      gridsize=40, cmap='hot', mincnt=1)
        plt.colorbar(h, ax=ax, label="Nº fotones")
    else:
        ax.text(0.5, 0.5, "Sin fotones esp. hacia adelante", ha='center', va='center',
                transform=ax.transAxes)
    z_end_lbl = f"{z_medium_end * scale:.1f}" if scale != 1e6 else f"{z_medium_end * scale:.0f}"
    ax.set_xlabel(f"x ({unit_lbl})")
    ax.set_ylabel(f"y ({unit_lbl})")
    ax.set_title(f"Esp. adelante (todos) — z = {z_end_lbl} {unit_lbl}")
    ax.set_aspect('equal')

    # ── Panel 3: Esp. adelante sin haces directos ────────────────────
    if has_scat:
        ax = axes[2]
        scat_arr = np.array(trans_scat_pts) * scale
        h = ax.hexbin(scat_arr[:, 0], scat_arr[:, 1],
                      gridsize=40, cmap='hot', mincnt=1)
        plt.colorbar(h, ax=ax, label="Nº fotones")
        ax.set_xlabel(f"x ({unit_lbl})")
        ax.set_ylabel(f"y ({unit_lbl})")
        n_direct = len(trans_pts) - len(trans_scat_pts)
        ax.set_title(f"Esp. adelante (sin directos, excl. {n_direct})\n"
                     f"z = {z_end_lbl} {unit_lbl}")
        ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "MC_exit_distribution.png"),
                dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Distribución de salida guardada en MC_exit_distribution.png  (ejes en {unit_lbl})")


def plot_polarization_maps(paths, exit_type, stokes_out,
                           z_medium_start, z_medium_end,
                           n_scatter_events=None,
                           model_label="", title_prefix="Polarización"):
    """
    Mapas de DoLP y AoLP para fotones esparcidos hacia adelante y hacia atrás.
    DoLP = √(Q² + U²) / I   (grado de polarización lineal)
    AoLP = ½·atan2(U, Q)    (ángulo de polarización)
    """
    cases = [
        ("Esp. hacia adelante", "transmitted", z_medium_end),
        ("Esp. hacia atrás",   "reflected",   z_medium_start),
    ]
    if n_scatter_events is not None:
        cases.append(("Esp. adelante (sin directos)", "transmitted_scat", z_medium_end))
    for exit_label, exit_key, z_plane in cases:
        if exit_key == "transmitted_scat":
            mask = (exit_type == 'transmitted') & (n_scatter_events > 0)
            fname_key = "transmitted_scat"
        else:
            mask = exit_type == exit_key
            fname_key = exit_key
        n_exit = int(np.sum(mask))
        if n_exit < 10:
            print(f"  Pocos fotones {exit_label.lower()} ({n_exit}) — se omite mapa de polarización.")
            continue

        S = stokes_out[mask]
        I, Q, U, V = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
        safe_I = np.where(np.abs(I) > 1e-30, I, 1.0)
        dolp = np.sqrt(Q**2 + U**2) / safe_I
        aolp = 0.5 * np.arctan2(U, Q) * 180.0 / np.pi  # en grados

        exit_pts = np.array([p[-1, :2] for p, m in zip(paths, mask) if m])

        xy_range = exit_pts.max() - exit_pts.min()
        if xy_range >= 0.5:
            scale, unit_lbl = 1e-3, "km"
        elif xy_range >= 5e-4:
            scale, unit_lbl = 1.0, "m"
        else:
            scale, unit_lbl = 1e6, "µm"

        pts = exit_pts * scale
        z_lbl = f"{z_plane * scale:.1f}" if scale != 1e6 else f"{z_plane * scale:.0f}"

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            f"Polarización — {exit_label} — {model_label}\n"
            f"plano z = {z_lbl} {unit_lbl}  ({n_exit} fotones)",
            fontweight='bold'
        )

        # DoLP
        sc1 = ax1.scatter(pts[:, 0], pts[:, 1], c=dolp, cmap='inferno',
                          s=2, vmin=0, vmax=1, alpha=0.7)
        plt.colorbar(sc1, ax=ax1, label="DoLP")
        ax1.set_xlabel(f"x ({unit_lbl})")
        ax1.set_ylabel(f"y ({unit_lbl})")
        ax1.set_title("DoLP = √(Q² + U²) / I")
        ax1.set_aspect('equal')

        # AoLP
        sc2 = ax2.scatter(pts[:, 0], pts[:, 1], c=aolp, cmap='hsv',
                          s=2, vmin=-90, vmax=90, alpha=0.7)
        plt.colorbar(sc2, ax=ax2, label="AoLP (°)")
        ax2.set_xlabel(f"x ({unit_lbl})")
        ax2.set_ylabel(f"y ({unit_lbl})")
        ax2.set_title("AoLP = ½·atan2(U, Q)")
        ax2.set_aspect('equal')

        plt.tight_layout()
        fname = f"MC_polarization_{fname_key}.png"
        plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150, bbox_inches='tight')
        plt.show()
        print(f"  Mapa de polarización ({exit_label}) guardado en {fname}")


def plot_stokes_histograms(exit_type, stokes_out, n_scatter_events=None,
                           model_label=""):
    """
    Histogramas de los componentes de Stokes normalizados (Q/I, U/I, V/I)
    y DoLP para fotones esparcidos hacia adelante (todos y sin directos).
    """
    cases = [
        ("Esp. hacia adelante", exit_type == 'transmitted', "MC_stokes_histograms.png"),
    ]
    if n_scatter_events is not None:
        cases.append((
            "Esp. adelante (sin directos)",
            (exit_type == 'transmitted') & (n_scatter_events > 0),
            "MC_stokes_histograms_scat.png",
        ))

    for case_label, mask, fname in cases:
        n_t = int(np.sum(mask))
        if n_t < 10:
            print(f"  Pocos fotones {case_label.lower()} ({n_t}) — se omite histograma de Stokes.")
            continue

        S = stokes_out[mask]
        I = S[:, 0]
        safe_I = np.where(np.abs(I) > 1e-30, I, 1.0)
        QI = S[:, 1] / safe_I
        UI = S[:, 2] / safe_I
        VI = S[:, 3] / safe_I
        dolp = np.sqrt(QI**2 + UI**2)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(
            f"Distribución de Stokes — {case_label} — {model_label}\n"
            f"({n_t} fotones)",
            fontweight='bold'
        )

        for ax, data, label, color in [
            (axes[0, 0], QI,   "Q / I", "steelblue"),
            (axes[0, 1], UI,   "U / I", "darkorange"),
            (axes[1, 0], VI,   "V / I", "seagreen"),
            (axes[1, 1], dolp, "DoLP",  "crimson"),
        ]:
            ax.hist(data, bins=80, color=color, alpha=0.7, edgecolor='black', linewidth=0.3)
            ax.axvline(np.mean(data), color='black', lw=1.5, ls='--',
                       label=f"media = {np.mean(data):.4f}")
            ax.set_xlabel(label)
            ax.set_ylabel("Conteo")
            ax.set_title(label)
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150, bbox_inches='tight')
        plt.show()
        print(f"  Histogramas de Stokes ({case_label}) guardados en {fname}")


def plot_exit_angles(exit_type, direction, n_scatter_events=None,
                     model_label=""):
    """
    Histogramas del ángulo polar de salida (respecto a la normal del plano)
    para fotones esparcidos hacia adelante (plano de salida) y hacia atrás
    (plano de entrada).  Incluye panel extra sin haces directos.

    θ_exit = arccos(|d_z|)  (ángulo con respecto a la normal del plano)
    """
    mask_fwd  = exit_type == 'transmitted'
    mask_back = exit_type == 'reflected'
    mask_fwd_scat = mask_fwd & (n_scatter_events > 0) if n_scatter_events is not None else None
    n_fwd  = int(np.sum(mask_fwd))
    n_back = int(np.sum(mask_back))
    n_fwd_scat = int(np.sum(mask_fwd_scat)) if mask_fwd_scat is not None else 0

    if n_fwd < 5 and n_back < 5:
        print("  Pocos fotones esparcidos — se omite gráfico de ángulos de salida.")
        return

    n_cols = 3 if (mask_fwd_scat is not None and n_fwd_scat >= 5) else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 6))
    fig.suptitle(
        f"Ángulo de salida respecto a la normal — {model_label}",
        fontweight='bold'
    )

    def _hist_angle(ax, mask, n, title, color):
        if n >= 5:
            dz = direction[mask, 2]
            theta = np.degrees(np.arccos(np.clip(np.abs(dz), 0, 1)))
            ax.hist(theta, bins=60, color=color, alpha=0.75,
                    edgecolor='black', linewidth=0.3)
            ax.axvline(np.mean(theta), color='black', lw=1.5, ls='--',
                       label=f"media = {np.mean(theta):.1f}°")
            ax.legend()
        else:
            ax.text(0.5, 0.5, f"Sin fotones ({n})",
                    ha='center', va='center', transform=ax.transAxes)
        ax.set_xlabel("Ángulo θ (°)")
        ax.set_ylabel("Número de fotones")
        ax.set_title(f"{title}\n({n} fotones)")
        ax.set_xlim(0, 90)
        ax.grid(True, alpha=0.3)

    _hist_angle(axes[0], mask_back, n_back,
                "Esp. hacia atrás — plano de entrada", 'tomato')
    _hist_angle(axes[1], mask_fwd, n_fwd,
                "Esp. hacia adelante — plano de salida", 'mediumseagreen')
    if n_cols == 3:
        _hist_angle(axes[2], mask_fwd_scat, n_fwd_scat,
                    "Esp. adelante (sin directos)", 'teal')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "MC_exit_angles.png"),
                dpi=150, bbox_inches='tight')
    plt.show()
    print("  Ángulos de salida guardados en MC_exit_angles.png")


def plot_exit_angles_xy(exit_type, direction, n_scatter_events=None,
                        model_label=""):
    """
    Distribución de los ángulos proyectados sobre los ejes x e y del plano
    para fotones que cruzan el plano de entrada (esp. hacia atrás) y el
    plano de salida (esp. hacia adelante).  Incluye caso sin haces directos.

    θ_x = arctan(d_x / |d_z|)   — ángulo en el plano xz
    θ_y = arctan(d_y / |d_z|)   — ángulo en el plano yz
    """
    entries = [
        ('reflected',   'Esp. hacia atrás — plano de entrada',   'tomato',         'back'),
        ('transmitted', 'Esp. hacia adelante — plano de salida', 'mediumseagreen', 'fwd'),
    ]
    if n_scatter_events is not None:
        entries.append(
            ('transmitted_scat', 'Esp. adelante (sin directos)', 'teal', 'fwd_scat'),
        )
    for exit_key, label, color, fname_suffix in entries:
        if exit_key == 'transmitted_scat':
            mask = (exit_type == 'transmitted') & (n_scatter_events > 0)
        else:
            mask = exit_type == exit_key
        n = int(np.sum(mask))
        if n < 5:
            print(f"  Pocos fotones ({n}) para {label} — se omite gráfico θ_x / θ_y.")
            continue

        dx = direction[mask, 0]
        dy = direction[mask, 1]
        dz = direction[mask, 2]
        safe_dz = np.where(np.abs(dz) > 1e-15, np.abs(dz), 1e-15)

        theta_x = np.degrees(np.arctan(dx / safe_dz))   # con signo, rango ≈ ±90°
        theta_y = np.degrees(np.arctan(dy / safe_dz))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            f"{label} — {model_label}\n"
            f"Distribución angular proyectada ({n} fotones)",
            fontweight='bold'
        )

        # ── θ_x ──────────────────────────────────────────────────────
        ax1.hist(theta_x, bins=60, color=color, alpha=0.75,
                 edgecolor='black', linewidth=0.3)
        ax1.axvline(np.mean(theta_x), color='black', lw=1.5, ls='--',
                    label=f"media = {np.mean(theta_x):.2f}°")
        ax1.set_xlabel("θ_x (°)")
        ax1.set_ylabel("Número de fotones")
        ax1.set_title("Ángulo en plano xz :  θ_x = arctan(d_x / |d_z|)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # ── θ_y ──────────────────────────────────────────────────────
        ax2.hist(theta_y, bins=60, color=color, alpha=0.75,
                 edgecolor='black', linewidth=0.3)
        ax2.axvline(np.mean(theta_y), color='black', lw=1.5, ls='--',
                    label=f"media = {np.mean(theta_y):.2f}°")
        ax2.set_xlabel("θ_y (°)")
        ax2.set_ylabel("Número de fotones")
        ax2.set_title("Ángulo en plano yz :  θ_y = arctan(d_y / |d_z|)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        fname = f"MC_exit_angles_xy_{fname_suffix}.png"
        plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150, bbox_inches='tight')
        plt.show()
        print(f"  Ángulos proyectados ({label}) guardados en {fname}")


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                           MAIN                                    ║
# ╚═══════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":

    print(f"Modelo seleccionado: {'RAYLEIGH' if USE_RAYLEIGH else 'MIE'}")
    print(f"Carpeta de salida: {OUTPUT_DIR}\n")

    if USE_RAYLEIGH:
        # Usar parámetros de Rayleigh definidos arriba
        delta          = RAYLEIGH_DELTA
        z_source       = RAYLEIGH_Z_SOURCE
        z_medium_start = RAYLEIGH_Z_MEDIUM_START
        z_medium_end   = RAYLEIGH_Z_MEDIUM_END
        mfp            = RAYLEIGH_MFP
        xy_limit       = RAYLEIGH_XY_LIMIT
        x_src          = RAYLEIGH_X_SRC
        y_src          = RAYLEIGH_Y_SRC

        optical_depth = (z_medium_end - z_medium_start) / mfp

        print("=" * 52)
        print(f"  {'PARÁMETROS RAYLEIGH':^50}")
        print("=" * 52)
        print(f"  Gas                  : {RAYLEIGH_GAS_NAME}")
        print(f"  Factor depol. δ      : {delta}")
        print(f"  Mean free path (mfp) : {mfp/1000:.1f} km")
        print(f"  µ_s = 1/mfp          : {1/mfp*1000:.4f} km⁻¹")
        print(f"  Espesor de la capa   : {(z_medium_end-z_medium_start)/1000:.0f} km")
        print(f"  Profundidad óptica τ : {optical_depth:.2f}")
        print("=" * 52)

        results = run_monte_carlo(
            use_rayleigh   = True,
            delta          = delta,
            z_medium_start = z_medium_start,
            z_medium_end   = z_medium_end,
            mfp            = mfp,
            xy_limit       = xy_limit,
            x_source       = x_src,
            y_source       = y_src,
            z_source       = z_source,
            n_photons      = RAYLEIGH_N_PHOTONS,
            max_scatters   = RAYLEIGH_MAX_SCATTERS,
            seed           = RAYLEIGH_SEED,
            Ntheta         = RAYLEIGH_NTHETA,
        )
        paths, exit_type, stats, theta_grid, P_grid, pdf_grid, cdf_grid, stokes_out, direction_out, n_scat = results

        model_label = "Rayleigh"
        subtitle    = f"{RAYLEIGH_GAS_NAME}  (δ = {delta})"

    else:
        # Usar parámetros de Mie definidos arriba
        radius     = MIE_RADIUS
        wavelength = MIE_WAVELENGTH
        m          = MIE_M
        z_source       = MIE_Z_SOURCE
        z_medium_start = MIE_Z_MEDIUM_START
        z_medium_end   = MIE_Z_MEDIUM_END
        mfp            = MIE_MFP
        xy_limit       = MIE_XY_LIMIT
        x_src          = MIE_X_SRC
        y_src          = MIE_Y_SRC

        optical_depth = (z_medium_end - z_medium_start) / mfp
        vis_km = 3.9 / (1.0 / mfp) / 1000.0

        print("=" * 52)
        print(f"  {'PARÁMETROS DEL AEROSOL (MIE)':^50}")
        print("=" * 52)
        print(f"  Radio de partícula   : {radius*1e6:.2f} µm")
        print(f"  Longitud de onda     : {wavelength*1e9:.0f} nm")
        print(f"  Índice de refracción : {m.real:.3f} + {m.imag:.4f}j")
        print(f"  Mean free path (mfp) : {mfp/1000:.1f} km")
        print(f"  µ_s = 1/mfp          : {1/mfp*1000:.3f} km⁻¹")
        print(f"  Espesor de la capa   : {(z_medium_end-z_medium_start)/1000:.0f} km")
        print(f"  Profundidad óptica τ : {optical_depth:.2f}")
        print(f"  Visibilidad estimada : ~{vis_km:.0f} km  (Koschmieder)")
        print("=" * 52)

        results = run_monte_carlo(
            use_rayleigh   = False,
            radius         = radius,
            wavelength     = wavelength,
            m              = m,
            z_medium_start = z_medium_start,
            z_medium_end   = z_medium_end,
            mfp            = mfp,
            xy_limit       = xy_limit,
            x_source       = x_src,
            y_source       = y_src,
            z_source       = z_source,
            n_photons      = MIE_N_PHOTONS,
            max_scatters   = MIE_MAX_SCATTERS,
            seed           = MIE_SEED,
            Ntheta         = MIE_NTHETA,
        )
        paths, exit_type, stats, theta_grid, P_grid, pdf_grid, cdf_grid, stokes_out, direction_out, n_scat = results

        model_label = "Mie"
        subtitle    = (f"r = {radius*1e6:.1f} µm,  λ = {wavelength*1e9:.0f} nm,  "
                       f"m = {m.real:.2f}+{m.imag:.3f}j")

    # ── Estadísticas completas ──────────────────────────────────────
    print("\n=== Estadísticas completas ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # ── Plots ───────────────────────────────────────────────────────

    # 1. Distribuciones: Phase function (polar) + PDF + CDF
    plot_distributions(theta_grid, P_grid, pdf_grid, cdf_grid,
                       model_label=model_label, subtitle=subtitle)

    # 2. Trayectorias 3-D
    plot_3d_trajectories(
        paths, exit_type,
        z_source       = z_source,
        z_medium_start = z_medium_start,
        z_medium_end   = z_medium_end,
        max_paths_to_plot = 300,
        alpha = 0.6, lw = 0.7,
        title = (f"{model_label} — mfp = {mfp/1000:.0f} km,  "
                 f"τ = {optical_depth:.2f}")
    )

    # 3. Barras + pie de estadísticas de salida
    plot_exit_statistics(stats, n_photons=stats["n_photons"])

    # 4. Distribución espacial en dos planos
    plot_exit_distribution(
        paths, exit_type, z_medium_start, z_medium_end,
        n_scatter_events=n_scat,
        title_prefix = (f"Distribución de salida — {model_label}  "
                        f"(τ = {optical_depth:.2f},  mfp = {mfp/1000:.0f} km)")
    )

    # 5. Mapas de polarización (DoLP, AoLP) para esp. adelante y atrás
    plot_polarization_maps(
        paths, exit_type, stokes_out,
        z_medium_start, z_medium_end,
        n_scatter_events=n_scat,
        model_label=model_label,
        title_prefix="Polarización"
    )

    # 6. Histogramas de componentes de Stokes
    plot_stokes_histograms(exit_type, stokes_out, n_scatter_events=n_scat,
                           model_label=model_label)

    # 7. Ángulos de salida en plano de entrada y salida
    plot_exit_angles(exit_type, direction_out, n_scatter_events=n_scat,
                     model_label=model_label)

    # 8. Ángulos proyectados θ_x, θ_y en plano de entrada y salida
    plot_exit_angles_xy(exit_type, direction_out, n_scatter_events=n_scat,
                        model_label=model_label)

    print(f"\nVerificación — Integral PDF (debe ser 1): "
          f"{np.trapezoid(pdf_grid, theta_grid):.6f}")
