//! Ising solver trait for pluggable Ising machine implementations
//!
//! This module defines the trait that custom Ising solvers must implement
//! to be used with the Deep Boltzmann Machine training algorithm.

use ndarray::{Array1, Array2};
use std::error::Error;

/// Configuration for the Ising solver
#[derive(Debug, Clone)]
pub struct IsingSolverConfig {
    /// Number of Gibbs sampling steps to perform
    pub num_steps: usize,
    /// Temperature parameter for sampling (default: 1.0)
    pub temperature: f64,
    /// Whether to use asynchronous updates
    pub asynchronous: bool,
    /// Random seed for reproducibility (optional)
    pub seed: Option<u64>,
}

impl Default for IsingSolverConfig {
    fn default() -> Self {
        Self {
            num_steps: 1,
            temperature: 1.0,
            asynchronous: true,
            seed: None,
        }
    }
}

/// Result type for Ising solver operations
pub type IsingSolverResult<T> = Result<T, Box<dyn Error>>;

/// Trait for Ising machine solvers used in DBM training
///
/// This trait abstracts the Ising machine implementation, allowing different
/// backends (hardware, GPU, CPU, etc.) to be plugged in.
pub trait IsingSolver: Send + Sync {
    /// Sample binary states using Gibbs sampling with the Ising model
    ///
    /// # Arguments
    /// * `couplings` - Interaction matrix J (weights between units)
    /// * `biases` - Local field h (biases for each unit)
    /// * `initial_state` - Initial configuration of spins/bits
    /// * `config` - Solver configuration
    ///
    /// # Returns
    /// Final state after sampling (binary values: 0 or 1)
    fn sample(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_state: &Array1<i8>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<i8>>;

    /// Sample with mean-field approximation
    ///
    /// Returns probabilities instead of binary samples
    ///
    /// # Arguments
    /// * `couplings` - Interaction matrix J
    /// * `biases` - Local field h
    /// * `initial_state` - Initial probabilities
    /// * `config` - Solver configuration
    ///
    /// # Returns
    /// Probabilities for each unit being in state 1
    fn sample_mean_field(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_probs: &Array1<f64>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<f64>>;

    /// Compute energy of a given configuration
    ///
    /// E = -sum_ij J_ij s_i s_j - sum_i h_i s_i
    ///
    /// # Arguments
    /// * `couplings` - Interaction matrix J
    /// * `biases` - Local field h
    /// * `state` - Current state configuration
    ///
    /// # Returns
    /// Energy of the configuration
    fn energy(
        &self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        state: &Array1<i8>,
    ) -> IsingSolverResult<f64> {
        let n = state.len();
        let mut energy = 0.0;

        // Coupling term: -sum_ij J_ij s_i s_j
        for i in 0..n {
            for j in 0..n {
                energy -= couplings[[i, j]] * (state[i] as f64) * (state[j] as f64);
            }
        }
        energy *= 0.5; // Avoid double counting

        // Bias term: -sum_i h_i s_i
        for i in 0..n {
            energy -= biases[i] * (state[i] as f64);
        }

        Ok(energy)
    }

    /// Get the name of this solver implementation
    fn name(&self) -> &str;

    /// Reset the solver state (useful for persistent contrastive divergence)
    fn reset(&mut self);
}

/// Sparse representation of coupling matrix for efficient computation
#[derive(Debug, Clone)]
pub struct SparseCoupling {
    /// Row indices
    pub rows: Vec<usize>,
    /// Column indices
    pub cols: Vec<usize>,
    /// Coupling values
    pub values: Vec<f64>,
    /// Matrix dimension
    pub size: usize,
}

impl SparseCoupling {
    /// Create a new sparse coupling matrix
    pub fn new(size: usize) -> Self {
        Self {
            rows: Vec::new(),
            cols: Vec::new(),
            values: Vec::new(),
            size,
        }
    }

    /// Add a coupling between two units
    pub fn add_coupling(&mut self, i: usize, j: usize, value: f64) {
        if value.abs() > 1e-10 {
            // Only store non-zero values
            self.rows.push(i);
            self.cols.push(j);
            self.values.push(value);
        }
    }

    /// Convert to dense matrix
    pub fn to_dense(&self) -> Array2<f64> {
        let mut dense = Array2::zeros((self.size, self.size));
        for idx in 0..self.rows.len() {
            dense[[self.rows[idx], self.cols[idx]]] = self.values[idx];
        }
        dense
    }

    /// Get number of non-zero elements
    pub fn nnz(&self) -> usize {
        self.values.len()
    }
}
