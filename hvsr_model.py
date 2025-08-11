import numpy as np

def compute_hvsr_model(thicknesses, vs_values, densities, freq_array):
    n_layers = len(thicknesses)
    hvsr_curve = np.zeros_like(freq_array)

    for i, freq in enumerate(freq_array):
        H_sum = 0.0
        V_sum = 0.0

        for j in range(n_layers - 1):
            Z1 = densities[j] * vs_values[j]
            Z2 = densities[j+1] * vs_values[j+1]

            R = (Z2 - Z1) / (Z2 + Z1)
            T = 2 * Z2 / (Z2 + Z1)

            wavelength = vs_values[j] / freq
            phase = (2 * np.pi * thicknesses[j]) / wavelength

            H_sum += T * np.abs(np.cos(phase))
            V_sum += T * np.abs(np.sin(phase))

        hvsr_curve[i] = H_sum / V_sum if V_sum != 0 else 0.0

    hvsr_curve /= np.max(hvsr_curve)
    return hvsr_curve
