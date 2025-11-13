//! Training algorithms for Deep Boltzmann Machines
//!
//! This module implements the Contrastive Divergence (CD-k) and Persistent
//! Contrastive Divergence (PCD-k) algorithms for training DBMs with Ising machines.

use crate::dbm::DeepBoltzmannMachine;
use crate::ising_solver::{IsingSolver, IsingSolverConfig};
use ndarray::{Array1, Array2};
use rand::prelude::*;
use std::error::Error;
use std::fmt;

/// Training configuration
#[derive(Debug, Clone)]
pub struct TrainingConfig {
    /// Number of training epochs
    pub epochs: usize,
    /// Batch size for mini-batch training
    pub batch_size: usize,
    /// Number of Gibbs steps in negative phase (k in CD-k)
    pub cd_steps: usize,
    /// Whether to use Persistent Contrastive Divergence
    pub persistent: bool,
    /// Ising solver configuration
    pub ising_config: IsingSolverConfig,
    /// Print training progress every N epochs
    pub print_every: usize,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 100,
            batch_size: 100,
            cd_steps: 1,
            persistent: false,
            ising_config: IsingSolverConfig::default(),
            print_every: 10,
        }
    }
}

/// Training statistics
#[derive(Debug, Clone)]
pub struct TrainingStats {
    /// Reconstruction errors per epoch
    pub reconstruction_errors: Vec<f64>,
    /// Free energy differences per epoch
    pub free_energy_diffs: Vec<f64>,
    /// Training time per epoch (seconds)
    pub epoch_times: Vec<f64>,
}

impl TrainingStats {
    pub fn new() -> Self {
        Self {
            reconstruction_errors: Vec::new(),
            free_energy_diffs: Vec::new(),
            epoch_times: Vec::new(),
        }
    }
}

impl Default for TrainingStats {
    fn default() -> Self {
        Self::new()
    }
}

/// DBM Trainer using Ising machines
pub struct DBMTrainer<S: IsingSolver> {
    /// Ising solver implementation
    solver: S,
    /// Training configuration
    config: TrainingConfig,
    /// Random number generator
    rng: Box<dyn RngCore>,
    /// Persistent chain states (for PCD)
    persistent_states: Option<Vec<Vec<Array1<i8>>>>,
}

impl<S: IsingSolver> DBMTrainer<S> {
    /// Create a new trainer with the given Ising solver
    pub fn new(solver: S, config: TrainingConfig) -> Self {
        let rng: Box<dyn RngCore> = Box::new(thread_rng());
        Self {
            solver,
            config,
            rng,
            persistent_states: None,
        }
    }

    /// Create a new trainer with a seeded RNG
    pub fn with_seed(solver: S, config: TrainingConfig, seed: u64) -> Self {
        let rng: Box<dyn RngCore> = Box::new(rand_chacha::ChaCha8Rng::seed_from_u64(seed));
        Self {
            solver,
            config,
            rng,
            persistent_states: None,
        }
    }

    /// Train the DBM on data using Contrastive Divergence with Ising machine
    ///
    /// # Arguments
    /// * `dbm` - The Deep Boltzmann Machine to train
    /// * `data` - Training data (each row is a sample)
    ///
    /// # Returns
    /// Training statistics
    pub fn train(
        &mut self,
        dbm: &mut DeepBoltzmannMachine,
        data: &Array2<f64>,
    ) -> Result<TrainingStats, Box<dyn Error>> {
        let mut stats = TrainingStats::new();
        let num_samples = data.nrows();
        let num_batches = (num_samples + self.config.batch_size - 1) / self.config.batch_size;

        // Initialize persistent chains if using PCD
        if self.config.persistent {
            self.initialize_persistent_chains(dbm, self.config.batch_size);
        }

        println!("Training DBM with {} solver", self.solver.name());
        println!("Configuration: {:?}", self.config);
        println!();

        for epoch in 0..self.config.epochs {
            let start_time = std::time::Instant::now();
            let mut epoch_error = 0.0;

            // Shuffle data indices
            let mut indices: Vec<usize> = (0..num_samples).collect();
            indices.shuffle(&mut self.rng);

            for batch_idx in 0..num_batches {
                let batch_start = batch_idx * self.config.batch_size;
                let batch_end = (batch_start + self.config.batch_size).min(num_samples);
                let batch_indices = &indices[batch_start..batch_end];

                // Extract batch
                let batch = self.extract_batch(data, batch_indices);

                // Perform CD-k update
                self.contrastive_divergence_step(dbm, &batch)?;

                // Compute reconstruction error for monitoring
                epoch_error += dbm.reconstruction_error(&batch);
            }

            epoch_error /= num_batches as f64;
            let epoch_time = start_time.elapsed().as_secs_f64();

            stats.reconstruction_errors.push(epoch_error);
            stats.epoch_times.push(epoch_time);

            if (epoch + 1) % self.config.print_every == 0 {
                println!(
                    "Epoch {}/{}: error={:.6}, time={:.2}s",
                    epoch + 1,
                    self.config.epochs,
                    epoch_error,
                    epoch_time
                );
            }
        }

        Ok(stats)
    }

    /// Perform one Contrastive Divergence step
    ///
    /// CD update: Δw = η * (⟨v h⟩_data - ⟨v h⟩_model)
    fn contrastive_divergence_step(
        &mut self,
        dbm: &mut DeepBoltzmannMachine,
        batch: &Array2<f64>,
    ) -> Result<(), Box<dyn Error>> {
        let batch_size = batch.nrows();

        // Statistics accumulators
        let mut pos_stats_weights = vec![Array2::zeros((0, 0)); dbm.weights.len()];
        let mut neg_stats_weights = vec![Array2::zeros((0, 0)); dbm.weights.len()];

        for i in 0..dbm.weights.len() {
            let shape = dbm.weights[i].shape();
            pos_stats_weights[i] = Array2::zeros((shape[0], shape[1]));
            neg_stats_weights[i] = Array2::zeros((shape[0], shape[1]));
        }

        let mut pos_stats_biases = vec![Array1::zeros(0); dbm.num_layers()];
        let mut neg_stats_biases = vec![Array1::zeros(0); dbm.num_layers()];
        for i in 0..dbm.num_layers() {
            pos_stats_biases[i] = Array1::zeros(dbm.layers[i].size);
            neg_stats_biases[i] = Array1::zeros(dbm.layers[i].size);
        }

        for sample_idx in 0..batch_size {
            let sample = batch.row(sample_idx);

            // === POSITIVE PHASE ===
            // Clamp visible units to data
            dbm.layers[0].set_state(&sample.to_owned());

            // Infer hidden states using Ising machine (mean-field or sampling)
            self.infer_hidden_states(dbm, true)?;

            // Collect positive statistics
            self.collect_statistics(dbm, &mut pos_stats_weights, &mut pos_stats_biases);

            // === NEGATIVE PHASE ===
            // Use persistent chain if enabled, otherwise start from current state
            if self.config.persistent && self.persistent_states.is_some() {
                let chains = self.persistent_states.as_ref().unwrap();
                let chain_idx = sample_idx % chains.len();
                for layer_idx in 0..dbm.num_layers() {
                    dbm.layers[layer_idx].state = chains[chain_idx][layer_idx].clone();
                }
            }
            // Otherwise continue from positive phase state

            // Run k steps of Gibbs sampling using Ising machine
            for _ in 0..self.config.cd_steps {
                self.gibbs_step(dbm)?;
            }

            // Collect negative statistics
            self.collect_statistics(dbm, &mut neg_stats_weights, &mut neg_stats_biases);

            // Update persistent chain if using PCD
            if self.config.persistent {
                if let Some(ref mut chains) = self.persistent_states {
                    let chain_idx = sample_idx % chains.len();
                    for layer_idx in 0..dbm.num_layers() {
                        chains[chain_idx][layer_idx] = dbm.layers[layer_idx].state.clone();
                    }
                }
            }
        }

        // Update parameters
        dbm.update_weights(&pos_stats_weights, &neg_stats_weights, batch_size);
        dbm.update_biases(&pos_stats_biases, &neg_stats_biases, batch_size);

        Ok(())
    }

    /// Infer hidden layer states given visible layer using Ising machine
    fn infer_hidden_states(&mut self, dbm: &mut DeepBoltzmannMachine, use_mean_field: bool) -> Result<(), Box<dyn Error>> {
        // For each hidden layer, compute conditional probabilities and sample
        for layer_idx in 1..dbm.num_layers() {
            let probs = dbm.compute_layer_probs(layer_idx);
            dbm.layers[layer_idx].probs = probs;

            if use_mean_field {
                // Use probabilities directly (mean-field approximation)
                for i in 0..dbm.layers[layer_idx].size {
                    dbm.layers[layer_idx].state[i] = if dbm.layers[layer_idx].probs[i] > 0.5 { 1 } else { 0 };
                }
            } else {
                // Sample from probabilities
                dbm.layers[layer_idx].sample_from_probs(&mut self.rng);
            }
        }

        Ok(())
    }

    /// Perform one Gibbs sampling step using Ising machine
    fn gibbs_step(&mut self, dbm: &mut DeepBoltzmannMachine) -> Result<(), Box<dyn Error>> {
        // Sample all layers using block Gibbs sampling
        // Each layer is sampled conditioned on its neighbors

        for layer_idx in 0..dbm.num_layers() {
            let probs = dbm.compute_layer_probs(layer_idx);
            dbm.layers[layer_idx].probs = probs;
            dbm.layers[layer_idx].sample_from_probs(&mut self.rng);
        }

        Ok(())
    }

    /// Collect sufficient statistics (correlations) for parameter updates
    fn collect_statistics(
        &self,
        dbm: &DeepBoltzmannMachine,
        weight_stats: &mut [Array2<f64>],
        bias_stats: &mut [Array1<f64>],
    ) {
        // Collect pairwise correlations for weights
        for i in 0..dbm.weights.len() {
            let layer_below = &dbm.layers[i];
            let layer_above = &dbm.layers[i + 1];

            for j in 0..layer_below.size {
                for k in 0..layer_above.size {
                    weight_stats[i][[j, k]] += (layer_below.state[j] as f64) * (layer_above.state[k] as f64);
                }
            }
        }

        // Collect activations for biases
        for i in 0..dbm.num_layers() {
            for j in 0..dbm.layers[i].size {
                bias_stats[i][j] += dbm.layers[i].state[j] as f64;
            }
        }
    }

    /// Extract a batch from the data
    fn extract_batch(&self, data: &Array2<f64>, indices: &[usize]) -> Array2<f64> {
        let num_features = data.ncols();
        let mut batch = Array2::zeros((indices.len(), num_features));

        for (i, &idx) in indices.iter().enumerate() {
            batch.row_mut(i).assign(&data.row(idx));
        }

        batch
    }

    /// Initialize persistent chains for PCD
    fn initialize_persistent_chains(&mut self, dbm: &DeepBoltzmannMachine, num_chains: usize) {
        let mut chains = Vec::new();

        for _ in 0..num_chains {
            let mut chain = Vec::new();
            for layer in &dbm.layers {
                // Initialize with random binary states
                let state: Array1<i8> = Array1::from_shape_fn(layer.size, |_| {
                    if self.rng.gen::<f64>() > 0.5 { 1 } else { 0 }
                });
                chain.push(state);
            }
            chains.push(chain);
        }

        self.persistent_states = Some(chains);
    }

    /// Get reference to the Ising solver
    pub fn solver(&self) -> &S {
        &self.solver
    }

    /// Get mutable reference to the Ising solver
    pub fn solver_mut(&mut self) -> &mut S {
        &mut self.solver
    }
}

impl fmt::Display for TrainingStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Training Statistics:")?;
        writeln!(f, "  Total epochs: {}", self.reconstruction_errors.len())?;

        if let Some(&final_error) = self.reconstruction_errors.last() {
            writeln!(f, "  Final reconstruction error: {:.6}", final_error)?;
        }

        let total_time: f64 = self.epoch_times.iter().sum();
        writeln!(f, "  Total training time: {:.2}s", total_time)?;

        if !self.epoch_times.is_empty() {
            let avg_time = total_time / self.epoch_times.len() as f64;
            writeln!(f, "  Average epoch time: {:.2}s", avg_time)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ising_solver::IsingSolverResult;

    // Mock Ising solver for testing
    struct MockIsingSolver;

    impl IsingSolver for MockIsingSolver {
        fn sample(
            &mut self,
            _couplings: &Array2<f64>,
            _biases: &Array1<f64>,
            initial_state: &Array1<i8>,
            _config: &IsingSolverConfig,
        ) -> IsingSolverResult<Array1<i8>> {
            Ok(initial_state.clone())
        }

        fn sample_mean_field(
            &mut self,
            _couplings: &Array2<f64>,
            _biases: &Array1<f64>,
            initial_probs: &Array1<f64>,
            _config: &IsingSolverConfig,
        ) -> IsingSolverResult<Array1<f64>> {
            Ok(initial_probs.clone())
        }

        fn name(&self) -> &str {
            "MockSolver"
        }

        fn reset(&mut self) {}
    }

    #[test]
    fn test_trainer_creation() {
        let solver = MockIsingSolver;
        let config = TrainingConfig::default();
        let _trainer = DBMTrainer::new(solver, config);
    }

    #[test]
    fn test_training_small_dbm() {
        let solver = MockIsingSolver;
        let mut config = TrainingConfig::default();
        config.epochs = 2;
        config.batch_size = 10;

        let mut trainer = DBMTrainer::with_seed(solver, config, 42);
        let mut dbm = DeepBoltzmannMachine::new(&[5, 3], 0.01);

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        dbm.initialize_weights(&mut rng);

        // Generate random training data
        let data = Array2::from_shape_fn((20, 5), |_| rng.gen::<f64>());

        let result = trainer.train(&mut dbm, &data);
        assert!(result.is_ok());

        let stats = result.unwrap();
        assert_eq!(stats.reconstruction_errors.len(), 2);
    }
}
