//! Simple CPU-based Ising solver implementation
//!
//! This module provides a reference implementation of the IsingSolver trait
//! using standard CPU-based Gibbs sampling.

use crate::ising_solver::{IsingSolver, IsingSolverConfig, IsingSolverResult};
use ndarray::{Array1, Array2};
use rand::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Simple Ising solver using CPU-based Gibbs sampling
///
/// This is a reference implementation suitable for small to medium problems.
/// For large-scale problems, consider using hardware-accelerated solvers.
pub struct SimpleIsingSolver {
    rng: ChaCha8Rng,
}

impl SimpleIsingSolver {
    /// Create a new simple Ising solver with random seed
    pub fn new() -> Self {
        Self {
            rng: ChaCha8Rng::from_entropy(),
        }
    }

    /// Create a new simple Ising solver with specified seed
    pub fn with_seed(seed: u64) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Compute local field for a single spin
    ///
    /// h_i = bias_i + sum_j J_ij * s_j
    fn compute_local_field(
        &self,
        idx: usize,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        state: &Array1<i8>,
    ) -> f64 {
        let mut field = biases[idx];
        for j in 0..state.len() {
            if j != idx {
                field += couplings[[idx, j]] * (state[j] as f64);
            }
        }
        field
    }

    /// Compute activation probability for a single unit
    ///
    /// p(s_i = 1) = sigmoid(h_i / T)
    fn activation_probability(&self, field: f64, temperature: f64) -> f64 {
        1.0 / (1.0 + (-field / temperature).exp())
    }
}

impl Default for SimpleIsingSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl IsingSolver for SimpleIsingSolver {
    fn sample(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_state: &Array1<i8>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<i8>> {
        let n = initial_state.len();
        let mut state = initial_state.clone();

        // Perform Gibbs sampling steps
        for _ in 0..config.num_steps {
            if config.asynchronous {
                // Asynchronous update: update spins one at a time in random order
                let mut update_order: Vec<usize> = (0..n).collect();
                update_order.shuffle(&mut self.rng);

                for &idx in &update_order {
                    let field = self.compute_local_field(idx, couplings, biases, &state);
                    let prob = self.activation_probability(field, config.temperature);

                    state[idx] = if self.rng.gen::<f64>() < prob { 1 } else { 0 };
                }
            } else {
                // Synchronous update: compute all probabilities first, then sample
                let mut probs = Array1::zeros(n);
                for i in 0..n {
                    let field = self.compute_local_field(i, couplings, biases, &state);
                    probs[i] = self.activation_probability(field, config.temperature);
                }

                for i in 0..n {
                    state[i] = if self.rng.gen::<f64>() < probs[i] { 1 } else { 0 };
                }
            }
        }

        Ok(state)
    }

    fn sample_mean_field(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_probs: &Array1<f64>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<f64>> {
        let n = initial_probs.len();
        let mut probs = initial_probs.clone();

        // Mean-field update: iterate until convergence
        for _ in 0..config.num_steps {
            let mut new_probs = Array1::zeros(n);

            for i in 0..n {
                // Compute expected local field using probabilities
                let mut field = biases[i];
                for j in 0..n {
                    if j != i {
                        field += couplings[[i, j]] * probs[j];
                    }
                }
                new_probs[i] = self.activation_probability(field, config.temperature);
            }

            probs = new_probs;
        }

        Ok(probs)
    }

    fn name(&self) -> &str {
        "SimpleIsingSolver"
    }

    fn reset(&mut self) {
        // Reset RNG to a new random state
        self.rng = ChaCha8Rng::from_entropy();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_simple_solver_creation() {
        let solver = SimpleIsingSolver::new();
        assert_eq!(solver.name(), "SimpleIsingSolver");
    }

    #[test]
    fn test_sample_basic() {
        let mut solver = SimpleIsingSolver::with_seed(42);

        let n = 5;
        let couplings = Array2::zeros((n, n));
        let biases = Array1::from_vec(vec![0.5, -0.5, 0.0, 1.0, -1.0]);
        let initial_state = Array1::from_vec(vec![1, 0, 1, 0, 1]);

        let config = IsingSolverConfig {
            num_steps: 10,
            temperature: 1.0,
            asynchronous: true,
            seed: Some(42),
        };

        let result = solver.sample(&couplings, &biases, &initial_state, &config);
        assert!(result.is_ok());

        let state = result.unwrap();
        assert_eq!(state.len(), n);
        assert!(state.iter().all(|&s| s == 0 || s == 1));
    }

    #[test]
    fn test_mean_field_basic() {
        let mut solver = SimpleIsingSolver::with_seed(42);

        let n = 3;
        let couplings = Array2::zeros((n, n));
        let biases = Array1::from_vec(vec![1.0, -1.0, 0.0]);
        let initial_probs = Array1::from_vec(vec![0.5, 0.5, 0.5]);

        let config = IsingSolverConfig {
            num_steps: 10,
            temperature: 1.0,
            asynchronous: false,
            seed: Some(42),
        };

        let result = solver.sample_mean_field(&couplings, &biases, &initial_probs, &config);
        assert!(result.is_ok());

        let probs = result.unwrap();
        assert_eq!(probs.len(), n);
        assert!(probs.iter().all(|&p| p >= 0.0 && p <= 1.0));

        // With positive bias, probability should be > 0.5
        assert!(probs[0] > 0.5);
        // With negative bias, probability should be < 0.5
        assert!(probs[1] < 0.5);
    }

    #[test]
    fn test_energy_computation() {
        let solver = SimpleIsingSolver::new();

        // Create a simple ferromagnetic Ising model
        let n = 3;
        let mut couplings = Array2::zeros((n, n));
        couplings[[0, 1]] = 1.0;
        couplings[[1, 0]] = 1.0;
        couplings[[1, 2]] = 1.0;
        couplings[[2, 1]] = 1.0;

        let biases = Array1::zeros(n);
        let state = Array1::from_vec(vec![1, 1, 1]);

        let energy = solver.energy(&couplings, &biases, &state).unwrap();

        // E = -sum_ij J_ij s_i s_j = -2 * (1*1*1 + 1*1*1) = -2
        assert_abs_diff_eq!(energy, -2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_asynchronous_vs_synchronous() {
        let mut solver1 = SimpleIsingSolver::with_seed(42);
        let mut solver2 = SimpleIsingSolver::with_seed(42);

        let n = 4;
        let couplings = Array2::from_shape_fn((n, n), |(i, j)| {
            if i != j { 0.1 } else { 0.0 }
        });
        let biases = Array1::zeros(n);
        let initial_state = Array1::from_vec(vec![1, 0, 1, 0]);

        let config_async = IsingSolverConfig {
            num_steps: 5,
            temperature: 1.0,
            asynchronous: true,
            seed: Some(42),
        };

        let config_sync = IsingSolverConfig {
            num_steps: 5,
            temperature: 1.0,
            asynchronous: false,
            seed: Some(42),
        };

        let state_async = solver1.sample(&couplings, &biases, &initial_state, &config_async).unwrap();
        let state_sync = solver2.sample(&couplings, &biases, &initial_state, &config_sync).unwrap();

        // Results should be different due to different update schemes
        // (though with the same seed, they might coincidentally be the same)
        assert_eq!(state_async.len(), n);
        assert_eq!(state_sync.len(), n);
    }
}
