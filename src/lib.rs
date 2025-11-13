//! Deep Boltzmann Machine training with Sparse Ising Machines
//!
//! This crate implements the algorithm from the paper:
//! "Training Deep Boltzmann Networks with Sparse Ising Machines"
//! by Niazi et al. (Nature Electronics, 2024)
//!
//! # Overview
//!
//! Deep Boltzmann Machines (DBMs) are generative models with multiple layers
//! of hidden units. This implementation uses Ising machines to perform the
//! Gibbs sampling required for training via Contrastive Divergence (CD-k).
//!
//! # Architecture
//!
//! The key components are:
//! - `IsingSolver`: Trait for pluggable Ising machine implementations
//! - `DeepBoltzmannMachine`: The DBM structure with layers and weights
//! - `DBMTrainer`: Training algorithm using Contrastive Divergence
//! - `SimpleIsingSolver`: Reference CPU-based implementation
//!
//! # Example
//!
//! ```rust
//! use dbm_cosm::prelude::*;
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//!
//! // Create a DBM with 784 visible units, 500 and 1000 hidden units
//! let mut dbm = DeepBoltzmannMachine::new(&[784, 500, 1000], 0.01);
//! let mut rng = ChaCha8Rng::seed_from_u64(42);
//! dbm.initialize_weights(&mut rng);
//!
//! // Create an Ising solver and trainer
//! let solver = SimpleIsingSolver::new();
//! let config = TrainingConfig {
//!     epochs: 100,
//!     batch_size: 100,
//!     cd_steps: 1,
//!     ..Default::default()
//! };
//! let mut trainer = DBMTrainer::new(solver, config);
//!
//! // Train on your data
//! // let stats = trainer.train(&mut dbm, &training_data)?;
//! ```

pub mod dbm;
pub mod ising_solver;
pub mod training;
pub mod solvers;

/// Prelude for convenient imports
pub mod prelude {
    pub use crate::dbm::{DBMLayer, DeepBoltzmannMachine};
    pub use crate::ising_solver::{IsingSolver, IsingSolverConfig, IsingSolverResult, SparseCoupling};
    pub use crate::solvers::simple::SimpleIsingSolver;
    pub use crate::training::{DBMTrainer, TrainingConfig, TrainingStats};
}
