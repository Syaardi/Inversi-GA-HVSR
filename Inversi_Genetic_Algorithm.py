import numpy as np
from hvsr_model import compute_hvsr_model

def run_genetic_algorithm(freq, amp_obs, vs_min, vs_max, h_min, h_max, qp, qs,
                          pop_size, n_iter, cx_rate, mut_prob, resolution):
    n_layers = len(vs_min)
    error_curve = []
    best_error = float('inf')
    best_model = None

    def generate_individual():
        vs = [np.random.uniform(vs_min[i], vs_max[i]) for i in range(n_layers)]
        h = [np.random.uniform(h_min[i], h_max[i]) for i in range(n_layers)]
        return vs, h

    def evaluate(vs, h):
        # Densitas dinamis berdasarkan Vs (Brocher 2005)
        densities = [0.31 * v + 1070 for v in vs]

        # Hitung model HVSR
        model = compute_hvsr_model(h, vs, densities, freq)

        # Hybrid error: log + linear
        log_err = np.mean((np.log10(amp_obs + 1e-6) - np.log10(model + 1e-6))**2)
        lin_err = np.mean((amp_obs - model)**2)
        error = 0.85 * log_err + 0.15 * lin_err

        # Penalti untuk model yang terlalu flat
        flatness = np.std(model)
        if flatness < 0.05:
            error += (0.05 - flatness) * 0.5

        # Penalti jika Vs tidak naik dengan kedalaman
        if any(np.diff(vs) < 0):
            error += 0.3

        return error, model

    # Initial population
    population = [generate_individual() for _ in range(pop_size)]

    for gen in range(n_iter):
        scored = []
        for vs, h in population:
            err, model = evaluate(vs, h)
            scored.append((err, vs, h, model))
            if err < best_error:
                best_error = err
                best_model = (vs, h, model)
        error_curve.append(best_error)

        # Selection: top 50%
        scored.sort(key=lambda x: x[0])
        selected = scored[:pop_size // 2]

        # Elitisme: simpan top 3 individu terbaik
        elite_individuals = [(ind[1], ind[2]) for ind in scored[:3]]
        new_population = elite_individuals.copy()

        # Simulated annealing: mutasi makin kecil saat generasi naik
        cooling_factor = 0.1 + 0.9 * (1.0 - gen / n_iter)

        # Crossover & Mutation
        while len(new_population) < pop_size:
            parent1 = selected[np.random.randint(len(selected))]
            parent2 = selected[np.random.randint(len(selected))]
            child_vs = []
            child_h = []
            for i in range(n_layers):
                # Crossover
                if np.random.rand() < cx_rate:
                    child_vs.append((parent1[1][i] + parent2[1][i]) / 2)
                    child_h.append((parent1[2][i] + parent2[2][i]) / 2)
                else:
                    child_vs.append(parent1[1][i])
                    child_h.append(parent1[2][i])
                # Mutasi adaptif dengan baseline cooling
                if np.random.rand() < mut_prob:
                    sigma_vs = resolution * (vs_max[i] - vs_min[i]) * (0.2 + 0.8 * cooling_factor)
                    sigma_h = resolution * (h_max[i] - h_min[i]) * cooling_factor
                    child_vs[i] += np.random.normal(0, sigma_vs)
                    child_h[i] += np.random.normal(0, sigma_h)
                    child_vs[i] = np.clip(child_vs[i], vs_min[i], vs_max[i])
                    child_h[i] = np.clip(child_h[i], h_min[i], h_max[i])
            new_population.append((child_vs, child_h))

        population = new_population

        if gen % 10 == 0 or gen == n_iter - 1:
            print(f"Gen {gen}: Best Error = {best_error:.6f}")

    best_vs, best_thickness, model_amp = best_model
    return best_error, model_amp, best_vs, best_thickness, error_curve