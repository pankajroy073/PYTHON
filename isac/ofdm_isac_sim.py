"""
Basic OFDM-Based Integrated Sensing and Communications (ISAC) Simulation
========================================================================
Simulates a unified monostatic OFDM-ISAC transceiver where a single shared
CP-OFDM waveform simultaneously performs:
  1. Wireless Communications: QPSK data transmission with comb-type pilots,
     multipath fading channel estimation, equalization, EVM, and BER evaluation.
  2. Monostatic Radar Sensing: Target echo reception at the co-located ISAC
     transceiver, communication-symbol division (reciprocal filtering),
     2D Range-Doppler FFT processing, and multi-target range/velocity estimation.
"""

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# 1. System Parameters
# =============================================================================
@dataclass
class ISACParams:
    fc: float = 28e9          # Carrier frequency: 28 GHz (5G NR FR2 mmWave)
    c: float = 3e8            # Speed of light (m/s)
    n_sc: int = 512           # Number of OFDM subcarriers
    n_sym: int = 256          # Number of OFDM symbols per frame
    n_cp: int = 128           # Cyclic prefix length (samples)
    delta_f: float = 120e3    # Subcarrier spacing: 120 kHz
    pilot_spacing: int = 8    # Comb pilot spacing across subcarriers

    @property
    def wavelength(self) -> float:
        return self.c / self.fc

    @property
    def bandwidth(self) -> float:
        return self.n_sc * self.delta_f

    @property
    def fs(self) -> float:
        return self.bandwidth  # Baseband sampling rate (Hz)

    @property
    def t_useful(self) -> float:
        return 1.0 / self.delta_f

    @property
    def t_cp(self) -> float:
        return self.n_cp / self.fs

    @property
    def t_sym(self) -> float:
        return self.t_useful + self.t_cp

    @property
    def range_res(self) -> float:
        return self.c / (2.0 * self.bandwidth)

    @property
    def max_range_cp(self) -> float:
        return self.c * self.t_cp / 2.0

    @property
    def vel_res(self) -> float:
        return self.wavelength / (2.0 * self.n_sym * self.t_sym)

    @property
    def max_vel(self) -> float:
        return self.wavelength / (4.0 * self.t_sym)


# =============================================================================
# 2. Shared OFDM-ISAC Transmitter
# =============================================================================
def qpsk_modulate(bits: np.ndarray) -> np.ndarray:
    """Gray-coded unit-power QPSK modulation."""
    b0 = bits[0::2]
    b1 = bits[1::2]
    return ((1 - 2 * b0) + 1j * (1 - 2 * b1)) / np.sqrt(2.0)


def qpsk_demodulate(symbols: np.ndarray) -> np.ndarray:
    """Hard-decision QPSK demodulation."""
    bits = np.empty(2 * symbols.size, dtype=int)
    bits[0::2] = (np.real(symbols) < 0).astype(int)
    bits[1::2] = (np.imag(symbols) < 0).astype(int)
    return bits


def build_ofdm_frame(params: ISACParams, rng: np.random.Generator):
    """
    Construct the shared frequency-time OFDM grid X[k, m] and convert it
    into a serialized time-domain CP-OFDM baseband signal.
    """
    # Comb-type pilot subcarrier indices (include last subcarrier to avoid edge extrapolation)
    pilot_idx = np.unique(
        np.append(np.arange(0, params.n_sc, params.pilot_spacing), params.n_sc - 1)
    )
    pilot_mask = np.zeros(params.n_sc, dtype=bool)
    pilot_mask[pilot_idx] = True
    data_idx = np.where(~pilot_mask)[0]

    # Generate random payload bits and QPSK data symbols
    n_data_re = data_idx.size * params.n_sym
    tx_bits = rng.integers(0, 2, size=2 * n_data_re)
    data_symbols = qpsk_modulate(tx_bits).reshape(data_idx.size, params.n_sym)

    # Assemble frequency-time grid X[k, m] (subcarriers centered around DC)
    tx_grid = np.zeros((params.n_sc, params.n_sym), dtype=np.complex128)
    tx_grid[pilot_idx, :] = (1.0 + 1j) / np.sqrt(2.0)  # Known constant QPSK pilots
    tx_grid[data_idx, :] = data_symbols

    # OFDM modulation: shift DC from center to bin 0 -> IFFT across subcarriers
    x_time = np.fft.ifft(np.fft.ifftshift(tx_grid, axes=0), axis=0, norm="ortho")

    # Prepend Cyclic Prefix (CP) and serialize into 1D baseband stream
    x_cp = np.vstack([x_time[-params.n_cp :, :], x_time])
    tx_signal = x_cp.ravel(order="F")

    return tx_signal, tx_grid, tx_bits, pilot_idx, data_idx


def add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add complex white Gaussian noise at a specified SNR (dB)."""
    sig_power = np.mean(np.abs(signal) ** 2)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = np.sqrt(noise_power / 2.0) * (
        rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape)
    )
    return signal + noise


# =============================================================================
# 3. Communication Channel & Receiver
# =============================================================================
def comm_multipath_channel(
    tx_signal: np.ndarray,
    params: ISACParams,
    snr_db: float,
    rng: np.random.Generator,
):
    """Pass TX signal through a frequency-selective multipath fading channel + AWGN."""
    # Example 4-tap Rician/multipath channel (delays well within CP)
    tap_delays = np.array([0, 4, 13, 29])
    tap_gains = np.array([
        0.85 * np.exp(1j * 0.2),
        0.35 * np.exp(-1j * 1.1),
        0.22 * np.exp(1j * 2.0),
        0.12 * np.exp(-1j * 0.7),
    ])

    h_cir = np.zeros(tap_delays[-1] + 1, dtype=np.complex128)
    h_cir[tap_delays] = tap_gains

    rx_clean = np.convolve(tx_signal, h_cir, mode="full")[: tx_signal.size]
    rx_comm = add_awgn(rx_clean, snr_db, rng)

    # Exact frequency response on centered subcarriers for reference plotting
    sc_freqs = (np.arange(params.n_sc) - params.n_sc / 2.0) * params.delta_f
    h_true = np.sum(
        tap_gains[:, None] * np.exp(-1j * 2.0 * np.pi * tap_delays[:, None] / params.fs * sc_freqs[None, :]),
        axis=0,
    )
    return rx_comm, h_true


def comm_receiver(
    rx_comm: np.ndarray,
    tx_grid: np.ndarray,
    tx_bits: np.ndarray,
    pilot_idx: np.ndarray,
    data_idx: np.ndarray,
    params: ISACParams,
):
    """Demodulate CP-OFDM frame, estimate channel from pilots, equalize, and compute BER."""
    n_total = params.n_sc + params.n_cp
    rx_mat = rx_comm.reshape(n_total, params.n_sym, order="F")
    rx_no_cp = rx_mat[params.n_cp :, :]

    # FFT back to centered subcarrier domain
    rx_grid = np.fft.fftshift(np.fft.fft(rx_no_cp, axis=0, norm="ortho"), axes=0)

    # Least-Squares (LS) channel estimate at pilot subcarriers
    h_pilots = rx_grid[pilot_idx, :] / tx_grid[pilot_idx, :]

    # Linear interpolation across all subcarriers for each OFDM symbol
    all_sc = np.arange(params.n_sc)
    h_est = np.empty_like(rx_grid)
    for m in range(params.n_sym):
        h_est[:, m] = np.interp(all_sc, pilot_idx, h_pilots[:, m].real) + 1j * np.interp(
            all_sc, pilot_idx, h_pilots[:, m].imag
        )

    # Zero-Forcing (ZF) equalization on data subcarriers
    rx_data_raw = rx_grid[data_idx, :]
    rx_data_eq = rx_data_raw / h_est[data_idx, :]

    # Demodulate bits and evaluate BER + EVM
    rx_bits = qpsk_demodulate(rx_data_eq.ravel())
    ber = np.mean(rx_bits != tx_bits)

    tx_data_ref = tx_grid[data_idx, :]
    evm_rms = np.sqrt(
        np.mean(np.abs(rx_data_eq - tx_data_ref) ** 2) / np.mean(np.abs(tx_data_ref) ** 2)
    )
    return rx_data_raw, rx_data_eq, h_est, ber, evm_rms


# =============================================================================
# 4. Monostatic Radar Sensing Channel & Receiver
# =============================================================================
def radar_sensing_channel(
    tx_signal: np.ndarray,
    targets: list[dict],
    params: ISACParams,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Simulate monostatic radar echoes from point targets on the serialized
    time-domain OFDM signal (exact fractional delay via frequency-domain shift
    + sample-by-sample continuous Doppler modulation).
    """
    n_samples = tx_signal.size
    t = np.arange(n_samples) / params.fs

    # Zero-padded FFT of TX waveform for linear (non-circular) fractional time delay
    n_pad = int(2 ** np.ceil(np.log2(n_samples + params.n_cp + 16)))
    freqs = np.fft.fftfreq(n_pad, d=1.0 / params.fs)
    tx_spectrum = np.fft.fft(tx_signal, n=n_pad)

    rx_echo = np.zeros(n_samples, dtype=np.complex128)
    for tgt in targets:
        r_m = tgt["range_m"]
        v_mps = tgt["vel_mps"]
        amp = tgt.get("amp", 1.0)

        tau = 2.0 * r_m / params.c               # Round-trip propagation delay (s)
        f_doppler = 2.0 * v_mps / params.wavelength  # Round-trip Doppler shift (Hz)

        # Delay TX waveform by tau
        delayed = np.fft.ifft(tx_spectrum * np.exp(-1j * 2.0 * np.pi * freqs * tau))[:n_samples]

        # Apply carrier phase shift and continuous-time Doppler shift
        carrier_phase = np.exp(-1j * 2.0 * np.pi * params.fc * tau)
        doppler_phasor = np.exp(1j * 2.0 * np.pi * f_doppler * t)
        rx_echo += amp * carrier_phase * delayed * doppler_phasor

    return add_awgn(rx_echo, snr_db, rng)


def radar_sensing_receiver(
    rx_radar: np.ndarray,
    tx_grid: np.ndarray,
    params: ISACParams,
    n_targets: int,
    pad_factor: int = 4,
):
    """
    Monostatic OFDM radar processing:
      1. CP removal & FFT to subcarrier-time grid Y_rad[k, m]
      2. Element-wise symbol division: H_rad[k, m] = Y_rad[k, m] / X[k, m]
      3. 2D Hann windowing + Range IFFT (across subcarriers) & Doppler FFT (across symbols)
      4. Local-maxima peak detection to estimate target ranges & velocities
    """
    n_total = params.n_sc + params.n_cp
    rx_mat = rx_radar.reshape(n_total, params.n_sym, order="F")
    rx_no_cp = rx_mat[params.n_cp :, :]
    rx_grid = np.fft.fftshift(np.fft.fft(rx_no_cp, axis=0, norm="ortho"), axes=0)

    # Remove communication data dependency via element-wise division
    h_rad = rx_grid / tx_grid

    # Apply 2D Hann window to suppress Range-Doppler sidelobes
    win_2d = np.hanning(params.n_sc)[:, None] * np.hanning(params.n_sym)[None, :]
    h_win = h_rad * win_2d

    # Zero-padded 2D Range-Doppler transform:
    # - Delay creates exp(-j*2*pi*k*df*tau) -> IFFT along axis=0 peaks at +tau
    # - Doppler creates exp(+j*2*pi*f_D*m*T_sym) -> FFT along axis=1 peaks at +f_D
    n_fft_r = pad_factor * params.n_sc
    n_fft_d = pad_factor * params.n_sym

    range_iff = np.fft.ifft(h_win, n=n_fft_r, axis=0) * n_fft_r
    rd_map = np.fft.fftshift(np.fft.fft(range_iff, n=n_fft_d, axis=1), axes=1)

    # Keep physically valid ranges within CP limit
    range_axis_full = np.arange(n_fft_r) * (params.c / (2.0 * params.bandwidth * pad_factor))
    valid_r = range_axis_full <= params.max_range_cp
    range_axis = range_axis_full[valid_r]
    rd_map = rd_map[valid_r, :]

    doppler_freqs = np.fft.fftshift(np.fft.fftfreq(n_fft_d, d=params.t_sym))
    vel_axis = doppler_freqs * params.wavelength / 2.0

    # Normalized power in dB
    rd_power = np.abs(rd_map) ** 2
    rd_db = 10.0 * np.log10(rd_power / np.max(rd_power) + 1e-12)

    # Simple 2D Non-Maximum Suppression (NMS) peak detector for top n_targets
    detected = detect_peaks_nms(
        rd_power, range_axis, vel_axis, n_targets=n_targets,
        guard_r=2 * pad_factor, guard_d=2 * pad_factor,
    )
    return rd_db, range_axis, vel_axis, detected


def detect_peaks_nms(
    rd_power: np.ndarray,
    range_axis: np.ndarray,
    vel_axis: np.ndarray,
    n_targets: int,
    guard_r: int,
    guard_d: int,
) -> list[dict]:
    """Iterative 2D peak extraction with mainlobe blanking."""
    work = rd_power.copy()
    peaks = []
    nr, nd = work.shape
    for _ in range(n_targets):
        r_idx, d_idx = np.unravel_index(np.argmax(work), work.shape)
        peaks.append({
            "range_m": float(range_axis[r_idx]),
            "vel_mps": float(vel_axis[d_idx]),
            "power_db": float(10.0 * np.log10(work[r_idx, d_idx] / np.max(rd_power) + 1e-12)),
        })
        # Blank neighborhood around detected mainlobe
        r0, r1 = max(0, r_idx - guard_r), min(nr, r_idx + guard_r + 1)
        d0, d1 = max(0, d_idx - guard_d), min(nd, d_idx + guard_d + 1)
        work[r0:r1, d0:d1] = 0.0

    return sorted(peaks, key=lambda x: x["range_m"])


# =============================================================================
# 5. Main Simulation & Visualization
# =============================================================================
def main():
    rng = np.random.default_rng(42)
    params = ISACParams()

    comm_snr_db = 20.0
    radar_snr_db = 5.0  # Pre-processing radar SNR (boosted by 10*log10(N_sc * N_sym) ~ +51 dB FFT gain!)

    targets = [
        {"range_m": 45.0,  "vel_mps":  22.0, "amp": 1.00},
        {"range_m": 112.0, "vel_mps": -34.0, "amp": 0.75},
        {"range_m": 185.0, "vel_mps":   8.5, "amp": 0.55},
    ]

    print("=" * 68)
    print("         OFDM-Based ISAC System Simulation Summary")
    print("=" * 68)
    print(f"Carrier Frequency     : {params.fc / 1e9:.1f} GHz (lambda = {params.wavelength * 1e3:.2f} mm)")
    print(f"Bandwidth             : {params.bandwidth / 1e6:.2f} MHz ({params.n_sc} subcarriers x {params.delta_f / 1e3:.0f} kHz)")
    print(f"OFDM Frame            : {params.n_sym} symbols (T_sym = {params.t_sym * 1e6:.2f} us, T_cp = {params.t_cp * 1e6:.2f} us)")
    print(f"Range Resolution      : {params.range_res:.2f} m   (Max CP range: {params.max_range_cp:.1f} m)")
    print(f"Velocity Resolution   : {params.vel_res:.2f} m/s (Max unambiguous: +/-{params.max_vel:.1f} m/s)")
    print("-" * 68)

    # 1) Shared ISAC Transmit Waveform
    tx_signal, tx_grid, tx_bits, pilot_idx, data_idx = build_ofdm_frame(params, rng)

    # 2) Communication Branch
    rx_comm, h_true = comm_multipath_channel(tx_signal, params, comm_snr_db, rng)
    rx_raw, rx_eq, h_est, ber, evm_rms = comm_receiver(
        rx_comm, tx_grid, tx_bits, pilot_idx, data_idx, params
    )

    print(f"[COMMUNICATIONS] SNR = {comm_snr_db:.1f} dB | Payload Bits = {tx_bits.size}")
    print(f"  -> Bit Error Rate (BER) : {ber:.2e}")
    print(f"  -> RMS EVM              : {evm_rms * 100:.2f} % ({20 * np.log10(evm_rms + 1e-12):.1f} dB)")
    print("-" * 68)

    # 3) Monostatic Radar Sensing Branch
    rx_radar = radar_sensing_channel(tx_signal, targets, params, radar_snr_db, rng)
    rd_db, range_axis, vel_axis, detected = radar_sensing_receiver(
        rx_radar, tx_grid, params, n_targets=len(targets)
    )

    print(f"[RADAR SENSING]  Pre-FFT SNR = {radar_snr_db:.1f} dB | Targets = {len(targets)}")
    print(f"  {'Target':<8} {'True R (m)':>11} {'Est R (m)':>11} {'True V (m/s)':>14} {'Est V (m/s)':>14} {'Peak (dB)':>11}")
    for idx, (gt, est) in enumerate(zip(sorted(targets, key=lambda x: x["range_m"]), detected), start=1):
        print(
            f"  #{idx:<7d} {gt['range_m']:>11.2f} {est['range_m']:>11.2f} "
            f"{gt['vel_mps']:>14.2f} {est['vel_mps']:>14.2f} {est['power_db']:>11.2f}"
        )
    print("=" * 68)

    # 4) Plot Communication & Sensing Results
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle("OFDM-Based Integrated Sensing and Communications (ISAC) Simulation", fontsize=14, fontweight="bold")

    # (a) Communication Channel Estimation
    ax = axes[0, 0]
    sc_mhz = (np.arange(params.n_sc) - params.n_sc / 2.0) * params.delta_f / 1e6
    ax.plot(sc_mhz, 20 * np.log10(np.abs(h_true)), label="True Channel |H(f)|", lw=2.0)
    ax.plot(sc_mhz, 20 * np.log10(np.abs(h_est[:, 0])), "--", label="Pilot LS Est. (Symbol 0)", lw=1.4)
    ax.set_title("Comm: Multipath Channel Frequency Response")
    ax.set_xlabel("Baseband Frequency (MHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # (b) Equalized QPSK Constellation
    ax = axes[0, 1]
    sample_idx = rng.choice(rx_eq.size, size=min(2500, rx_eq.size), replace=False)
    ax.scatter(rx_raw.ravel()[sample_idx].real, rx_raw.ravel()[sample_idx].imag,
               s=6, alpha=0.18, color="tab:gray", label="Unequalized")
    ax.scatter(rx_eq.ravel()[sample_idx].real, rx_eq.ravel()[sample_idx].imag,
               s=8, alpha=0.45, color="tab:blue", label="ZF Equalized")
    ideal = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2.0)
    ax.scatter(ideal.real, ideal.imag, s=90, marker="x", lw=2.2, color="crimson", label="Ideal QPSK")
    ax.set_title(f"Comm: QPSK Constellation (SNR={comm_snr_db:.0f} dB, BER={ber:.1e}, EVM={evm_rms*100:.1f}%)")
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)

    # (c) 2D Range-Doppler Map
    ax = axes[1, 0]
    vel_mask = np.abs(vel_axis) <= 80.0
    r_mask = range_axis <= 250.0
    im = ax.pcolormesh(
        vel_axis[vel_mask],
        range_axis[r_mask],
        rd_db[np.ix_(r_mask, vel_mask)],
        shading="auto",
        cmap="viridis",
        vmin=-45,
        vmax=0,
    )
    for idx, tgt in enumerate(targets):
        ax.scatter(
            tgt["vel_mps"], tgt["range_m"],
            s=130, facecolors="none", edgecolors="red", lw=2.0,
            label="True Targets" if idx == 0 else None,
        )
    for idx, est in enumerate(detected):
        ax.scatter(
            est["vel_mps"], est["range_m"],
            s=55, marker="+", color="white", lw=1.8,
            label="Estimated Peaks" if idx == 0 else None,
        )
    fig.colorbar(im, ax=ax, label="Normalized Power (dB)")
    ax.set_title(f"Sensing: 2D Range-Doppler Map (Pre-FFT SNR={radar_snr_db:.0f} dB)")
    ax.set_xlabel("Radial Velocity (m/s)")
    ax.set_ylabel("Range (m)")
    ax.legend(loc="upper right", fontsize=8.5)

    # (d) 1D Range Profile (Max Projection over Doppler)
    ax = axes[1, 1]
    range_profile_db = np.max(rd_db[r_mask, :], axis=1)
    ax.plot(range_axis[r_mask], range_profile_db, color="tab:purple", lw=1.6, label="Max-over-Doppler Cut")
    for idx, tgt in enumerate(targets):
        ax.axvline(
            tgt["range_m"], color="red", ls="--", alpha=0.7, lw=1.2,
            label="True Target Range" if idx == 0 else None,
        )
    ax.set_title("Sensing: 1D Range Profile")
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Normalized Power (dB)")
    ax.set_ylim(-45, 3)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    out_file = "ofdm_isac_results.png"
    plt.savefig(out_file, dpi=160)
    print(f"Saved simulation plots to: {out_file}")


if __name__ == "__main__":
    main()
