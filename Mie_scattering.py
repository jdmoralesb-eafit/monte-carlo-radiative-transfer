import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# SIZE PARAMETER AND NMAX
# ============================================================

def size_parameter(radius, wavelength, n_medium=1.0):

    wavelength_medium = wavelength / n_medium

    return 2.0 * np.pi * radius / wavelength_medium


def N_max_wiscombe(x):

    return int(np.floor(x + 4*x**(1/3) + 2))


# ============================================================
# RICCATI–BESSEL FUNCTIONS
# ============================================================

def riccati_bessel(x, Nmax):

    psi = np.zeros(Nmax+1, dtype=np.complex128)
    chi = np.zeros(Nmax+1, dtype=np.complex128)
    xi  = np.zeros(Nmax+1, dtype=np.complex128)

    psi_der = np.zeros(Nmax+1, dtype=np.complex128)
    xi_der  = np.zeros(Nmax+1, dtype=np.complex128)

    # initial values
    psi[0] = np.sin(x)
    psi[1] = np.sin(x)/x - np.cos(x)

    chi[0] = np.cos(x)
    chi[1] = np.cos(x)/x + np.sin(x)

    # recurrence
    for n in range(1, Nmax):

        psi[n+1] = ((2*n+1)/x)*psi[n] - psi[n-1]
        chi[n+1] = ((2*n+1)/x)*chi[n] - chi[n-1]

    xi = psi + 1j*chi

    # derivatives
    psi_der[0] = np.cos(x)
    xi_der[0]  = np.cos(x) - 1j*np.sin(x)

    for n in range(1, Nmax+1):

        psi_der[n] = psi[n-1] - n/x * psi[n]
        xi_der[n]  = xi[n-1] - n/x * xi[n]

    return psi, psi_der, xi, xi_der


# ============================================================
# LOG DERIVATIVE (Wiscombe method)
# ============================================================

def log_derivative(mx, Nmax):

    D = np.zeros(Nmax+1, dtype=np.complex128)

    D[Nmax] = 0.0 + 0.0j

    for n in range(Nmax, 0, -1):

        D[n-1] = n/mx - 1.0/(D[n] + n/mx)

    return D


# ============================================================
# MIE COEFFICIENTS
# ============================================================

def mie_coefficients(m, x, Nmax, psi, xi):

    D = log_derivative(m*x, Nmax)

    an = np.zeros(Nmax, dtype=np.complex128)
    bn = np.zeros(Nmax, dtype=np.complex128)

    for n in range(1, Nmax+1):

        psi_n = psi[n]
        psi_nm1 = psi[n-1]

        xi_n = xi[n]
        xi_nm1 = xi[n-1]

        numerator_a = (D[n]/m + n/x)*psi_n - psi_nm1
        denominator_a = (D[n]/m + n/x)*xi_n - xi_nm1

        numerator_b = (m*D[n] + n/x)*psi_n - psi_nm1
        denominator_b = (m*D[n] + n/x)*xi_n - xi_nm1

        an[n-1] = numerator_a / denominator_a
        bn[n-1] = numerator_b / denominator_b

    return an, bn


# ============================================================
# ANGULAR FUNCTIONS
# ============================================================

def angular_functions(theta, Nmax):

    mu = np.cos(theta)

    pi = np.zeros(Nmax+1)
    tau = np.zeros(Nmax+1)

    pi[1] = 1.0

    for n in range(2, Nmax+1):

        pi[n] = ((2*n-1)/(n-1))*mu*pi[n-1] - (n/(n-1))*pi[n-2]

    for n in range(1, Nmax+1):

        tau[n] = n*mu*pi[n] - (n+1)*pi[n-1]

    return pi, tau


# ============================================================
# S1 AND S2
# ============================================================

def mie_S1_S2(theta, an, bn, Nmax):

    pi, tau = angular_functions(theta, Nmax)

    S1 = 0.0 + 0.0j
    S2 = 0.0 + 0.0j

    for n in range(1, Nmax+1):

        factor = (2*n+1)/(n*(n+1))

        S1 += factor*(an[n-1]*pi[n] + bn[n-1]*tau[n])
        S2 += factor*(an[n-1]*tau[n] + bn[n-1]*pi[n])

    return S1, S2


# ============================================================
# PHASE FUNCTION AND PDF
# ============================================================

def mie_phase_function(radius, wavelength, m, n_medium=1.0, Ntheta=1000):

    theta = np.linspace(0, np.pi, Ntheta)

    x = size_parameter(radius, wavelength, n_medium)

    Nmax = N_max_wiscombe(x)

    psi, psi_der, xi, xi_der = riccati_bessel(x, Nmax)

    an, bn = mie_coefficients(m, x, Nmax, psi, xi)

    S11 = np.zeros(Ntheta)

    for i in range(Ntheta):

        S1, S2 = mie_S1_S2(theta[i], an, bn, Nmax)

        S11[i] = (np.abs(S1)**2 + np.abs(S2)**2)/2


    integral = np.trapezoid(S11*np.sin(theta), theta) * 2*np.pi

    P = S11 / integral

    pdf = 2*np.pi * P * np.sin(theta)

    return theta, P, pdf


# ============================================================
# POLAR PLOT (360°)
# ============================================================

def plot_phase_polar(theta, P):

    theta_full = np.concatenate([theta, 2*np.pi - theta[::-1]])
    P_full     = np.concatenate([P,     P[::-1]])

    plt.figure()

    ax = plt.subplot(111, projection='polar')

    ax.plot(theta_full, P_full)

    ax.set_title("Mie Phase Function (360°)")

    plt.show()


# ============================================================
# PDF PLOT
# ============================================================

def plot_pdf(theta, pdf):

    plt.figure()

    plt.plot(theta*180/np.pi, pdf)

    plt.xlabel("Angle (degrees)")
    plt.ylabel("Probability Density")

    plt.title("Angular Probability Density")

    plt.grid()

    plt.show()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    radius = 1e-6
    wavelength = 550e-9
    m = 1.33 + 0.01j

    theta, P, pdf = mie_phase_function(radius, wavelength, m)

    print("Integral PDF =", np.trapezoid(pdf, theta))

    plot_phase_polar(theta, P)

    plot_pdf(theta, pdf)
