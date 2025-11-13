//! Deep Boltzmann Machine implementation
//!
//! This module implements the Deep Boltzmann Machine structure and operations
//! for training with Ising machines.

use ndarray::{Array1, Array2, Axis};
use rand::Rng;
// Serialization support can be added with ndarray-serde if needed
use std::fmt;

/// Layer in a Deep Boltzmann Machine
#[derive(Debug, Clone)]
pub struct DBMLayer {
    /// Number of units in this layer
    pub size: usize,
    /// Current state of units (binary: 0 or 1)
    pub state: Array1<i8>,
    /// Probabilities for each unit
    pub probs: Array1<f64>,
    /// Biases for each unit
    pub biases: Array1<f64>,
}

impl DBMLayer {
    /// Create a new DBM layer
    pub fn new(size: usize) -> Self {
        Self {
            size,
            state: Array1::zeros(size),
            probs: Array1::from_elem(size, 0.5),
            biases: Array1::zeros(size),
        }
    }

    /// Initialize biases with small random values
    pub fn initialize_biases<R: Rng>(&mut self, rng: &mut R, scale: f64) {
        for i in 0..self.size {
            self.biases[i] = rng.gen::<f64>() * scale - scale / 2.0;
        }
    }

    /// Set the state from data
    pub fn set_state(&mut self, data: &Array1<f64>) {
        assert_eq!(data.len(), self.size);
        for i in 0..self.size {
            self.state[i] = if data[i] > 0.5 { 1 } else { 0 };
            self.probs[i] = data[i];
        }
    }

    /// Sample from probabilities
    pub fn sample_from_probs<R: Rng>(&mut self, rng: &mut R) {
        for i in 0..self.size {
            self.state[i] = if rng.gen::<f64>() < self.probs[i] { 1 } else { 0 };
        }
    }
}

/// Deep Boltzmann Machine with multiple layers
#[derive(Debug, Clone)]
pub struct DeepBoltzmannMachine {
    /// Layers in the network (including visible layer)
    pub layers: Vec<DBMLayer>,
    /// Weight matrices between adjacent layers
    /// weights[i] connects layers[i] to layers[i+1]
    pub weights: Vec<Array2<f64>>,
    /// Learning rate for weight updates
    pub learning_rate: f64,
    /// Momentum coefficient
    pub momentum: f64,
    /// Weight decay (L2 regularization)
    pub weight_decay: f64,
    /// Velocity matrices for momentum
    velocity: Vec<Array2<f64>>,
    /// Bias velocities for momentum
    bias_velocity: Vec<Array1<f64>>,
}

impl DeepBoltzmannMachine {
    /// Create a new DBM with specified layer sizes
    ///
    /// # Arguments
    /// * `layer_sizes` - Number of units in each layer (first is visible layer)
    /// * `learning_rate` - Learning rate for training
    ///
    /// # Example
    /// ```
    /// use dbm_cosm::dbm::DeepBoltzmannMachine;
    ///
    /// // Create DBM with 784 visible, 500 hidden1, 500 hidden2, 2000 hidden3
    /// let dbm = DeepBoltzmannMachine::new(&[784, 500, 500, 2000], 0.01);
    /// ```
    pub fn new(layer_sizes: &[usize], learning_rate: f64) -> Self {
        assert!(layer_sizes.len() >= 2, "Need at least 2 layers");

        let mut layers = Vec::new();
        for &size in layer_sizes {
            layers.push(DBMLayer::new(size));
        }

        let mut weights = Vec::new();
        let mut velocity = Vec::new();
        for i in 0..layer_sizes.len() - 1 {
            let w = Array2::zeros((layer_sizes[i], layer_sizes[i + 1]));
            let v = Array2::zeros((layer_sizes[i], layer_sizes[i + 1]));
            weights.push(w);
            velocity.push(v);
        }

        let mut bias_velocity = Vec::new();
        for size in layer_sizes {
            bias_velocity.push(Array1::zeros(*size));
        }

        Self {
            layers,
            weights,
            learning_rate,
            momentum: 0.9,
            weight_decay: 0.0002,
            velocity,
            bias_velocity,
        }
    }

    /// Initialize weights with small random values
    pub fn initialize_weights<R: Rng>(&mut self, rng: &mut R) {
        let scale = 0.01;
        for w in &mut self.weights {
            let (rows, cols) = (w.nrows(), w.ncols());
            for i in 0..rows {
                for j in 0..cols {
                    w[[i, j]] = rng.gen::<f64>() * scale - scale / 2.0;
                }
            }
        }

        for layer in &mut self.layers {
            layer.initialize_biases(rng, 0.01);
        }
    }

    /// Get number of layers (including visible)
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Get visible layer size
    pub fn visible_size(&self) -> usize {
        self.layers[0].size
    }

    /// Compute activation probabilities for a layer given adjacent layers
    ///
    /// For layer i: p(h_i = 1) = sigmoid(b_i + W_{i-1}^T h_{i-1} + W_i h_{i+1})
    pub fn compute_layer_probs(&self, layer_idx: usize) -> Array1<f64> {
        let layer = &self.layers[layer_idx];
        let mut activation = layer.biases.clone();

        // Input from layer below
        if layer_idx > 0 {
            let below = &self.layers[layer_idx - 1];
            let w = &self.weights[layer_idx - 1];
            for i in 0..layer.size {
                for j in 0..below.size {
                    activation[i] += w[[j, i]] * (below.state[j] as f64);
                }
            }
        }

        // Input from layer above
        if layer_idx < self.layers.len() - 1 {
            let above = &self.layers[layer_idx + 1];
            let w = &self.weights[layer_idx];
            for i in 0..layer.size {
                for j in 0..above.size {
                    activation[i] += w[[i, j]] * (above.state[j] as f64);
                }
            }
        }

        // Apply sigmoid
        activation.mapv(|x| 1.0 / (1.0 + (-x).exp()))
    }

    /// Update weights using gradients from positive and negative phases
    ///
    /// Δw = lr * (E_data[v h] - E_model[v h]) - weight_decay * w
    pub fn update_weights(
        &mut self,
        pos_stats: &[Array2<f64>],
        neg_stats: &[Array2<f64>],
        batch_size: usize,
    ) {
        for i in 0..self.weights.len() {
            let w = &mut self.weights[i];
            let v = &mut self.velocity[i];

            let gradient = (&pos_stats[i] - &neg_stats[i]) / (batch_size as f64);

            // Momentum update
            *v = &*v * self.momentum + &gradient * self.learning_rate;

            // Weight decay
            *w = &*w * (1.0 - self.weight_decay) + &*v;
        }
    }

    /// Update biases using gradients from positive and negative phases
    pub fn update_biases(
        &mut self,
        pos_stats: &[Array1<f64>],
        neg_stats: &[Array1<f64>],
        batch_size: usize,
    ) {
        for i in 0..self.layers.len() {
            let b = &mut self.layers[i].biases;
            let v = &mut self.bias_velocity[i];

            let gradient = (&pos_stats[i] - &neg_stats[i]) / (batch_size as f64);

            // Momentum update
            *v = &*v * self.momentum + &gradient * self.learning_rate;
            *b = &*b + &*v;
        }
    }

    /// Compute reconstruction error (for monitoring training)
    pub fn reconstruction_error(&self, data: &Array2<f64>) -> f64 {
        let mut error = 0.0;
        let batch_size = data.nrows();

        for sample in data.axis_iter(Axis(0)) {
            let visible = &self.layers[0].probs;
            for i in 0..visible.len() {
                let diff = sample[i] - visible[i];
                error += diff * diff;
            }
        }

        error / (batch_size as f64)
    }

    /// Get total number of parameters
    pub fn num_parameters(&self) -> usize {
        let mut total = 0;

        // Count weights
        for w in &self.weights {
            total += w.len();
        }

        // Count biases
        for layer in &self.layers {
            total += layer.size;
        }

        total
    }
}

impl fmt::Display for DeepBoltzmannMachine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Deep Boltzmann Machine:")?;
        writeln!(f, "  Layers: {:?}", self.layers.iter().map(|l| l.size).collect::<Vec<_>>())?;
        writeln!(f, "  Total parameters: {}", self.num_parameters())?;
        writeln!(f, "  Learning rate: {}", self.learning_rate)?;
        writeln!(f, "  Momentum: {}", self.momentum)?;
        writeln!(f, "  Weight decay: {}", self.weight_decay)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_dbm_creation() {
        let dbm = DeepBoltzmannMachine::new(&[784, 500, 500], 0.01);
        assert_eq!(dbm.num_layers(), 3);
        assert_eq!(dbm.visible_size(), 784);
        assert_eq!(dbm.weights.len(), 2);
    }

    #[test]
    fn test_weight_initialization() {
        let mut dbm = DeepBoltzmannMachine::new(&[10, 20, 10], 0.01);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        dbm.initialize_weights(&mut rng);

        // Check weights are non-zero
        assert!(dbm.weights[0].iter().any(|&x| x != 0.0));
    }

    #[test]
    fn test_layer_probs() {
        let mut dbm = DeepBoltzmannMachine::new(&[5, 3, 2], 0.01);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        dbm.initialize_weights(&mut rng);

        // Set some states
        dbm.layers[0].state = Array1::from_vec(vec![1, 0, 1, 0, 1]);
        dbm.layers[2].state = Array1::from_vec(vec![1, 0]);

        let probs = dbm.compute_layer_probs(1);
        assert_eq!(probs.len(), 3);
        assert!(probs.iter().all(|&p| p >= 0.0 && p <= 1.0));
    }
}
