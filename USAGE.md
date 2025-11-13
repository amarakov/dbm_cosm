# Deep Boltzmann Machine Usage Guide

This guide provides detailed instructions on how to use the DBM-COSM library to train Deep Boltzmann Machines with custom Ising solvers.

## Table of Contents

1. [Getting Started](#getting-started)
2. [Understanding the Components](#understanding-the-components)
3. [Preparing Your Data](#preparing-your-data)
4. [Creating a Deep Boltzmann Machine](#creating-a-deep-boltzmann-machine)
5. [Implementing Your Ising Solver](#implementing-your-ising-solver)
6. [Training the Model](#training-the-model)
7. [Using the Trained Model](#using-the-trained-model)
8. [Advanced Topics](#advanced-topics)
9. [Troubleshooting](#troubleshooting)
10. [Complete Examples](#complete-examples)

---

## Getting Started

### Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
dbm_cosm = "0.1.0"
rand = "0.8"
rand_chacha = "0.3"
ndarray = "0.15"
```

### Minimal Example

```rust
use dbm_cosm::prelude::*;
use ndarray::Array2;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Create DBM
    let mut dbm = DeepBoltzmannMachine::new(&[784, 500, 100], 0.01);

    // 2. Initialize weights
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    dbm.initialize_weights(&mut rng);

    // 3. Create solver and trainer
    let solver = SimpleIsingSolver::with_seed(42);
    let config = TrainingConfig::default();
    let mut trainer = DBMTrainer::new(solver, config);

    // 4. Train (with your data)
    let data = Array2::zeros((100, 784)); // Replace with real data
    let stats = trainer.train(&mut dbm, &data)?;

    println!("{}", stats);
    Ok(())
}
```

---

## Understanding the Components

### 1. Deep Boltzmann Machine (`DeepBoltzmannMachine`)

A DBM is an undirected probabilistic graphical model with multiple layers of binary stochastic units.

**Key properties:**
- `layers`: Vector of `DBMLayer` structs (visible + hidden layers)
- `weights`: Weight matrices between adjacent layers
- `learning_rate`: Step size for gradient descent
- `momentum`: Momentum coefficient (default: 0.9)
- `weight_decay`: L2 regularization (default: 0.0002)

**Key methods:**
```rust
// Create new DBM with specified architecture
let dbm = DeepBoltzmannMachine::new(&[visible_size, h1_size, h2_size], learning_rate);

// Initialize weights randomly
dbm.initialize_weights(&mut rng);

// Compute layer activation probabilities
let probs = dbm.compute_layer_probs(layer_index);

// Calculate reconstruction error
let error = dbm.reconstruction_error(&data);
```

### 2. Ising Solver (`IsingSolver` trait)

The Ising solver performs Gibbs sampling using the Ising model formulation:

```
E = -Σ_ij J_ij s_i s_j - Σ_i h_i s_i
```

where:
- `J_ij` are couplings (weights) between units
- `h_i` are local fields (biases)
- `s_i ∈ {0, 1}` are binary states

**Required methods:**
```rust
pub trait IsingSolver {
    // Sample binary states via Gibbs sampling
    fn sample(&mut self, couplings: &Array2<f64>, biases: &Array1<f64>,
              initial_state: &Array1<i8>, config: &IsingSolverConfig)
              -> IsingSolverResult<Array1<i8>>;

    // Sample with mean-field approximation
    fn sample_mean_field(&mut self, couplings: &Array2<f64>, biases: &Array1<f64>,
                         initial_probs: &Array1<f64>, config: &IsingSolverConfig)
                         -> IsingSolverResult<Array1<f64>>;

    // Compute energy of configuration
    fn energy(&self, couplings: &Array2<f64>, biases: &Array1<f64>,
              state: &Array1<i8>) -> IsingSolverResult<f64>;

    fn name(&self) -> &str;
    fn reset(&mut self);
}
```

### 3. Trainer (`DBMTrainer`)

Implements the Contrastive Divergence algorithm:

**Training algorithm (CD-k):**
1. **Positive phase**: Clamp visible units to data, infer hidden units
2. **Negative phase**: Run k steps of Gibbs sampling
3. **Update**: Adjust weights based on correlation differences

**Weight update rule:**
```
Δw_ij = η * (⟨v_i h_j⟩_data - ⟨v_i h_j⟩_model)
```

---

## Preparing Your Data

### Data Format

Data should be in `ndarray::Array2<f64>` format:
- **Rows**: Training samples
- **Columns**: Features
- **Values**: Binary (0.0 or 1.0) or continuous [0.0, 1.0]

### Example: Loading MNIST

```rust
use ndarray::Array2;

fn load_mnist() -> Result<Array2<f64>, Box<dyn std::error::Error>> {
    // Assume you have MNIST data as bytes
    let images = load_mnist_images("train-images.idx3-ubyte")?;
    let num_samples = images.len() / (28 * 28);

    let mut data = Array2::zeros((num_samples, 28 * 28));

    for i in 0..num_samples {
        for j in 0..(28 * 28) {
            // Normalize to [0, 1] and binarize
            let pixel = images[i * 28 * 28 + j] as f64 / 255.0;
            data[[i, j]] = if pixel > 0.5 { 1.0 } else { 0.0 };
        }
    }

    Ok(data)
}
```

### Data Preprocessing Best Practices

1. **Normalization**: Scale values to [0, 1]
2. **Binarization**: For binary DBMs, threshold at 0.5
3. **Shuffling**: Shuffle training data between epochs
4. **Validation split**: Reserve 10-20% for validation

```rust
fn preprocess_data(raw_data: &Array2<f64>) -> Array2<f64> {
    // Normalize
    let max_val = raw_data.iter().cloned().fold(0.0_f64, f64::max);
    let normalized = raw_data / max_val;

    // Binarize
    normalized.mapv(|x| if x > 0.5 { 1.0 } else { 0.0 })
}
```

---

## Creating a Deep Boltzmann Machine

### Choosing the Architecture

The architecture is specified as a slice of layer sizes:

```rust
// Small network for testing
let dbm = DeepBoltzmannMachine::new(&[784, 100, 50], 0.01);

// Paper architecture for MNIST
let dbm = DeepBoltzmannMachine::new(&[784, 500, 500, 2000], 0.01);

// Deep network
let dbm = DeepBoltzmannMachine::new(&[784, 1000, 1000, 1000, 2000], 0.005);
```

**Architecture guidelines:**
- **Visible layer**: Match your input dimensionality (e.g., 784 for MNIST)
- **Hidden layers**: Generally decreasing or same size
- **Depth**: 2-4 hidden layers typical
- **Width**: Depends on complexity and data size

### Hyperparameters

```rust
let mut dbm = DeepBoltzmannMachine::new(&[784, 500, 1000], 0.01);

// Adjust learning rate
dbm.learning_rate = 0.005;

// Adjust momentum (higher = more smoothing)
dbm.momentum = 0.95;

// Adjust weight decay (L2 regularization)
dbm.weight_decay = 0.0001;
```

**Hyperparameter tuning tips:**
- **Learning rate**: Start with 0.01, decrease if unstable
- **Momentum**: 0.9-0.95 typically works well
- **Weight decay**: 0.0001-0.001 for regularization

### Weight Initialization

```rust
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

let mut rng = ChaCha8Rng::seed_from_u64(42); // For reproducibility
dbm.initialize_weights(&mut rng);
```

Weights are initialized with small random values drawn from uniform distribution in `[-0.005, 0.005]`.

---

## Implementing Your Ising Solver

### Using the Reference Solver

For CPU-based training or testing:

```rust
use dbm_cosm::prelude::SimpleIsingSolver;

// With random seed
let solver = SimpleIsingSolver::new();

// With fixed seed for reproducibility
let solver = SimpleIsingSolver::with_seed(42);
```

### Implementing a Custom Solver

#### Step 1: Define Your Solver Struct

```rust
use dbm_cosm::prelude::*;
use ndarray::{Array1, Array2};

pub struct MyHardwareIsingSolver {
    // Your hardware-specific fields
    device_id: usize,
    buffer_size: usize,
    // ... other fields
}

impl MyHardwareIsingSolver {
    pub fn new(device_id: usize) -> Self {
        Self {
            device_id,
            buffer_size: 0,
        }
    }

    // Helper methods for hardware communication
    fn send_to_device(&mut self, data: &[f64]) -> Result<(), Box<dyn Error>> {
        // TODO: Implement device communication
        Ok(())
    }

    fn receive_from_device(&self, size: usize) -> Result<Vec<i8>, Box<dyn Error>> {
        // TODO: Implement device communication
        Ok(vec![0; size])
    }
}
```

#### Step 2: Implement IsingSolver Trait

```rust
impl IsingSolver for MyHardwareIsingSolver {
    fn sample(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_state: &Array1<i8>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<i8>> {
        let n = initial_state.len();

        // 1. Prepare data for hardware
        let coupling_data: Vec<f64> = couplings.iter().cloned().collect();
        let bias_data: Vec<f64> = biases.iter().cloned().collect();
        let state_data: Vec<i8> = initial_state.iter().cloned().collect();

        // 2. Transfer to hardware
        self.send_to_device(&coupling_data)?;
        self.send_to_device(&bias_data)?;
        // Set initial state...

        // 3. Run hardware for specified number of steps
        // self.run_sampling(config.num_steps, config.temperature)?;

        // 4. Read back results
        let result_state = self.receive_from_device(n)?;

        // 5. Convert to Array1
        Ok(Array1::from_vec(result_state))
    }

    fn sample_mean_field(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_probs: &Array1<f64>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<f64>> {
        // Similar implementation but returns probabilities
        // If your hardware doesn't support mean-field, you can:
        // 1. Run multiple samples and average
        // 2. Use sigmoid(field) approximation

        let n = initial_probs.len();
        let mut probs = Array1::zeros(n);

        // Option 1: Multiple samples
        let num_samples = 10;
        for _ in 0..num_samples {
            let initial = initial_probs.mapv(|p| if p > 0.5 { 1 } else { 0 });
            let sample = self.sample(couplings, biases, &initial, config)?;
            for i in 0..n {
                probs[i] += sample[i] as f64 / num_samples as f64;
            }
        }

        Ok(probs)
    }

    fn name(&self) -> &str {
        "MyHardwareIsingSolver"
    }

    fn reset(&mut self) {
        // Reset hardware state if needed
        // This is called when using Persistent CD
    }
}
```

#### Example: FPGA Solver

```rust
pub struct FPGAIsingSolver {
    device: FPGADevice,
    input_buffer: DeviceBuffer<f64>,
    output_buffer: DeviceBuffer<i8>,
}

impl FPGAIsingSolver {
    pub fn new(device_path: &str) -> Result<Self, Box<dyn Error>> {
        let device = FPGADevice::open(device_path)?;
        let input_buffer = device.allocate_buffer(MAX_BUFFER_SIZE)?;
        let output_buffer = device.allocate_buffer(MAX_BUFFER_SIZE)?;

        Ok(Self {
            device,
            input_buffer,
            output_buffer,
        })
    }
}

impl IsingSolver for FPGAIsingSolver {
    fn sample(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_state: &Array1<i8>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<i8>> {
        // Write couplings to device memory
        self.input_buffer.write_matrix(couplings)?;
        self.input_buffer.write_vector(biases)?;
        self.input_buffer.write_state(initial_state)?;

        // Configure and run
        self.device.set_num_steps(config.num_steps)?;
        self.device.set_temperature(config.temperature)?;
        self.device.set_mode(if config.asynchronous {
            FPGAMode::Asynchronous
        } else {
            FPGAMode::Synchronous
        })?;

        self.device.execute()?;

        // Read back results
        let state = self.output_buffer.read_state(initial_state.len())?;
        Ok(Array1::from_vec(state))
    }

    // ... implement other methods
}
```

#### Example: GPU Solver (CUDA)

```rust
use cudarc::driver::*;

pub struct GPUIsingSolver {
    device: CudaDevice,
    kernel: CudaFunction,
}

impl IsingSolver for GPUIsingSolver {
    fn sample(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_state: &Array1<i8>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<i8>> {
        let n = initial_state.len();

        // Allocate device memory
        let d_couplings = self.device.htod_copy(couplings.as_slice().unwrap())?;
        let d_biases = self.device.htod_copy(biases.as_slice().unwrap())?;
        let d_state = self.device.htod_copy(initial_state.as_slice().unwrap())?;

        // Launch kernel
        let cfg = LaunchConfig::for_num_elems(n as u32);
        self.kernel.launch(
            cfg,
            (&d_couplings, &d_biases, &d_state, config.num_steps, config.temperature)
        )?;

        // Copy back
        let result = self.device.dtoh_sync_copy(&d_state)?;
        Ok(Array1::from_vec(result))
    }

    // ... implement other methods
}
```

---

## Training the Model

### Basic Training

```rust
use dbm_cosm::prelude::*;

fn train_basic(dbm: &mut DeepBoltzmannMachine, data: &Array2<f64>)
    -> Result<TrainingStats, Box<dyn std::error::Error>> {

    // Create solver
    let solver = SimpleIsingSolver::with_seed(42);

    // Configure training
    let config = TrainingConfig {
        epochs: 100,
        batch_size: 100,
        cd_steps: 1,
        persistent: false,
        ising_config: IsingSolverConfig {
            num_steps: 1,
            temperature: 1.0,
            asynchronous: true,
            seed: Some(42),
        },
        print_every: 10,
    };

    // Create trainer
    let mut trainer = DBMTrainer::with_seed(solver, config, 42);

    // Train
    let stats = trainer.train(dbm, data)?;

    Ok(stats)
}
```

### Training Configuration Options

```rust
pub struct TrainingConfig {
    pub epochs: usize,           // Number of training epochs
    pub batch_size: usize,       // Mini-batch size
    pub cd_steps: usize,         // k in CD-k (Gibbs steps)
    pub persistent: bool,        // Use Persistent CD
    pub ising_config: IsingSolverConfig,
    pub print_every: usize,      // Print progress every N epochs
}
```

**Recommended configurations:**

**For quick testing:**
```rust
let config = TrainingConfig {
    epochs: 10,
    batch_size: 50,
    cd_steps: 1,       // CD-1
    persistent: false,
    ..Default::default()
};
```

**For good accuracy:**
```rust
let config = TrainingConfig {
    epochs: 100,
    batch_size: 100,
    cd_steps: 5,       // CD-5
    persistent: false,
    ..Default::default()
};
```

**For best accuracy (slower):**
```rust
let config = TrainingConfig {
    epochs: 200,
    batch_size: 100,
    cd_steps: 10,      // CD-10
    persistent: true,  // PCD-10
    ..Default::default()
};
```

### Persistent Contrastive Divergence (PCD)

PCD maintains persistent chains that evolve slowly, leading to better gradient estimates:

```rust
let config = TrainingConfig {
    epochs: 100,
    batch_size: 100,
    cd_steps: 5,
    persistent: true,   // Enable PCD
    ..Default::default()
};
```

**When to use PCD:**
- ✅ More stable gradients
- ✅ Better for deep networks
- ✅ Recommended for production training
- ❌ Slightly more memory
- ❌ Requires more epochs to converge

### Monitoring Training

```rust
let stats = trainer.train(dbm, data)?;

println!("Training completed!");
println!("Final reconstruction error: {:.6}",
         stats.reconstruction_errors.last().unwrap());
println!("Total training time: {:.2}s",
         stats.epoch_times.iter().sum::<f64>());

// Plot training curve
for (epoch, &error) in stats.reconstruction_errors.iter().enumerate() {
    println!("Epoch {}: error = {:.6}", epoch + 1, error);
}
```

### Training with Validation

```rust
fn train_with_validation(
    dbm: &mut DeepBoltzmannMachine,
    train_data: &Array2<f64>,
    val_data: &Array2<f64>,
) -> Result<(), Box<dyn std::error::Error>> {

    let solver = SimpleIsingSolver::with_seed(42);
    let config = TrainingConfig {
        epochs: 100,
        batch_size: 100,
        cd_steps: 5,
        persistent: true,
        print_every: 5,
        ..Default::default()
    };

    let mut trainer = DBMTrainer::with_seed(solver, config, 42);

    // Train for a few epochs
    let mut best_val_error = f64::INFINITY;
    let mut patience = 0;

    for epoch in 0..100 {
        // Train for one epoch
        let mut epoch_config = trainer.config.clone();
        epoch_config.epochs = 1;
        trainer.config = epoch_config;

        trainer.train(dbm, train_data)?;

        // Validate
        let val_error = dbm.reconstruction_error(val_data);
        println!("Epoch {}: val_error = {:.6}", epoch + 1, val_error);

        // Early stopping
        if val_error < best_val_error {
            best_val_error = val_error;
            patience = 0;
            // Save model checkpoint here
        } else {
            patience += 1;
            if patience > 10 {
                println!("Early stopping at epoch {}", epoch + 1);
                break;
            }
        }
    }

    Ok(())
}
```

---

## Using the Trained Model

### Inference

Once trained, you can use the DBM for various tasks:

#### 1. Reconstruction

```rust
fn reconstruct(dbm: &mut DeepBoltzmannMachine, input: &Array1<f64>) -> Array1<f64> {
    // Set visible layer
    dbm.layers[0].set_state(input);

    // Infer hidden layers (mean-field)
    for layer_idx in 1..dbm.num_layers() {
        let probs = dbm.compute_layer_probs(layer_idx);
        dbm.layers[layer_idx].probs = probs;
        // Use probabilities directly (no sampling)
        for i in 0..dbm.layers[layer_idx].size {
            dbm.layers[layer_idx].state[i] =
                if dbm.layers[layer_idx].probs[i] > 0.5 { 1 } else { 0 };
        }
    }

    // Reconstruct visible layer
    let visible_probs = dbm.compute_layer_probs(0);
    visible_probs
}
```

#### 2. Feature Extraction

```rust
fn extract_features(dbm: &mut DeepBoltzmannMachine, data: &Array2<f64>) -> Array2<f64> {
    let num_samples = data.nrows();
    let hidden_size = dbm.layers[1].size;
    let mut features = Array2::zeros((num_samples, hidden_size));

    for i in 0..num_samples {
        let sample = data.row(i).to_owned();
        dbm.layers[0].set_state(&sample);

        // Get first hidden layer activations
        let probs = dbm.compute_layer_probs(1);
        features.row_mut(i).assign(&probs);
    }

    features
}
```

#### 3. Generation (Sampling)

```rust
use rand::Rng;

fn generate_samples(
    dbm: &mut DeepBoltzmannMachine,
    num_samples: usize,
    num_gibbs_steps: usize,
) -> Array2<f64> {
    let mut rng = rand::thread_rng();
    let visible_size = dbm.visible_size();
    let mut samples = Array2::zeros((num_samples, visible_size));

    for i in 0..num_samples {
        // Random initialization
        for layer in &mut dbm.layers {
            layer.sample_from_probs(&mut rng);
        }

        // Run Gibbs sampling
        for _ in 0..num_gibbs_steps {
            for layer_idx in 0..dbm.num_layers() {
                let probs = dbm.compute_layer_probs(layer_idx);
                dbm.layers[layer_idx].probs = probs;
                dbm.layers[layer_idx].sample_from_probs(&mut rng);
            }
        }

        // Store sample
        for j in 0..visible_size {
            samples[[i, j]] = dbm.layers[0].probs[j];
        }
    }

    samples
}
```

### Saving and Loading Models

```rust
use std::fs::File;
use std::io::{Write, Read};

// Save weights
fn save_model(dbm: &DeepBoltzmannMachine, path: &str) -> std::io::Result<()> {
    let mut file = File::create(path)?;

    // Write architecture
    writeln!(file, "{}", dbm.num_layers())?;
    for layer in &dbm.layers {
        writeln!(file, "{}", layer.size)?;
    }

    // Write weights
    for w in &dbm.weights {
        for val in w.iter() {
            writeln!(file, "{}", val)?;
        }
    }

    // Write biases
    for layer in &dbm.layers {
        for val in layer.biases.iter() {
            writeln!(file, "{}", val)?;
        }
    }

    Ok(())
}

// Load weights
fn load_model(path: &str) -> std::io::Result<DeepBoltzmannMachine> {
    let mut file = File::open(path)?;
    let mut contents = String::new();
    file.read_to_string(&mut contents)?;

    let mut lines = contents.lines();

    // Read architecture
    let num_layers: usize = lines.next().unwrap().parse().unwrap();
    let mut layer_sizes = Vec::new();
    for _ in 0..num_layers {
        layer_sizes.push(lines.next().unwrap().parse().unwrap());
    }

    let mut dbm = DeepBoltzmannMachine::new(&layer_sizes, 0.01);

    // Read weights
    for w in &mut dbm.weights {
        for i in 0..w.nrows() {
            for j in 0..w.ncols() {
                w[[i, j]] = lines.next().unwrap().parse().unwrap();
            }
        }
    }

    // Read biases
    for layer in &mut dbm.layers {
        for i in 0..layer.size {
            layer.biases[i] = lines.next().unwrap().parse().unwrap();
        }
    }

    Ok(dbm)
}
```

---

## Advanced Topics

### Sparse Coupling Matrices

For large networks, use sparse representations:

```rust
use dbm_cosm::ising_solver::SparseCoupling;

// Create sparse coupling matrix
let mut sparse = SparseCoupling::new(1000);

// Add only non-zero couplings
for (i, j, value) in important_connections {
    sparse.add_coupling(i, j, value);
}

println!("Sparsity: {:.2}%",
         100.0 * sparse.nnz() as f64 / (sparse.size * sparse.size) as f64);

// Convert to dense when needed
let dense = sparse.to_dense();
```

### Custom Learning Rate Schedules

```rust
fn train_with_schedule(
    dbm: &mut DeepBoltzmannMachine,
    data: &Array2<f64>,
) -> Result<(), Box<dyn std::error::Error>> {

    let solver = SimpleIsingSolver::with_seed(42);
    let mut config = TrainingConfig::default();
    config.epochs = 1; // Train one epoch at a time

    let mut trainer = DBMTrainer::with_seed(solver, config, 42);

    let schedule = [0.01, 0.005, 0.002, 0.001, 0.0005];

    for (epoch_block, &lr) in schedule.iter().enumerate() {
        dbm.learning_rate = lr;
        println!("Epoch block {}: lr = {}", epoch_block + 1, lr);

        for _ in 0..20 {
            trainer.train(dbm, data)?;
        }
    }

    Ok(())
}
```

### Multi-GPU Training

If your solver supports multiple GPUs:

```rust
pub struct MultiGPUIsingSolver {
    solvers: Vec<GPUIsingSolver>,
    current_gpu: usize,
}

impl MultiGPUIsingSolver {
    pub fn new(num_gpus: usize) -> Self {
        let mut solvers = Vec::new();
        for gpu_id in 0..num_gpus {
            solvers.push(GPUIsingSolver::new(gpu_id));
        }
        Self {
            solvers,
            current_gpu: 0,
        }
    }
}

impl IsingSolver for MultiGPUIsingSolver {
    fn sample(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_state: &Array1<i8>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<i8>> {
        // Round-robin GPU selection
        let result = self.solvers[self.current_gpu]
            .sample(couplings, biases, initial_state, config)?;

        self.current_gpu = (self.current_gpu + 1) % self.solvers.len();
        Ok(result)
    }

    // ... implement other methods
}
```

### Temperature Annealing

For better sampling quality:

```rust
fn train_with_annealing(
    dbm: &mut DeepBoltzmannMachine,
    data: &Array2<f64>,
) -> Result<(), Box<dyn std::error::Error>> {

    let solver = SimpleIsingSolver::with_seed(42);
    let mut config = TrainingConfig::default();

    // Start with high temperature, gradually decrease
    let temperatures = [2.0, 1.5, 1.0, 0.8, 0.5];

    for (phase, &temp) in temperatures.iter().enumerate() {
        println!("Phase {}: Temperature = {}", phase + 1, temp);
        config.ising_config.temperature = temp;
        config.epochs = 20;

        let mut trainer = DBMTrainer::new(solver.clone(), config.clone());
        trainer.train(dbm, data)?;
    }

    Ok(())
}
```

---

## Troubleshooting

### Common Issues

#### 1. Reconstruction Error Not Decreasing

**Possible causes:**
- Learning rate too high or too low
- Insufficient training epochs
- Wrong data preprocessing
- Network architecture not suitable

**Solutions:**
```rust
// Try lower learning rate
dbm.learning_rate = 0.005;

// Increase epochs
config.epochs = 200;

// Use more CD steps
config.cd_steps = 5;

// Try PCD
config.persistent = true;
```

#### 2. Training is Very Slow

**Solutions:**
- Reduce batch size
- Use fewer CD steps initially
- Implement GPU/FPGA solver
- Use smaller network for testing

```rust
// Fast configuration for testing
let config = TrainingConfig {
    epochs: 10,
    batch_size: 50,
    cd_steps: 1,
    ..Default::default()
};
```

#### 3. Out of Memory

**Solutions:**
- Reduce batch size
- Use smaller network
- Use sparse matrices
- Process data in chunks

```rust
// Train in smaller batches
config.batch_size = 32;

// Or train on data chunks
for chunk in data.axis_chunks_iter(Axis(0), 1000) {
    trainer.train(dbm, &chunk.to_owned())?;
}
```

#### 4. Ising Solver Errors

Check solver configuration:

```rust
// Verify solver works independently
let test_couplings = Array2::zeros((10, 10));
let test_biases = Array1::zeros(10);
let test_state = Array1::zeros(10);
let config = IsingSolverConfig::default();

let result = solver.sample(&test_couplings, &test_biases, &test_state, &config);
assert!(result.is_ok());
```

### Debugging Tips

#### Enable verbose logging:

```rust
config.print_every = 1; // Print every epoch
```

#### Check gradients:

```rust
// Monitor weight changes
let initial_weights = dbm.weights[0].clone();
trainer.train(dbm, &small_batch)?;
let weight_diff = &dbm.weights[0] - &initial_weights;
let avg_change = weight_diff.iter().map(|x| x.abs()).sum::<f64>() / weight_diff.len() as f64;
println!("Average weight change: {}", avg_change);
```

#### Validate energy function:

```rust
// Energy should decrease with training
let energy_before = solver.energy(&couplings, &biases, &state)?;
// ... train ...
let energy_after = solver.energy(&couplings, &biases, &state)?;
assert!(energy_after < energy_before);
```

---

## Complete Examples

### Example 1: Binary MNIST Classification

```rust
use dbm_cosm::prelude::*;
use ndarray::Array2;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load MNIST (assuming you have a loader)
    let train_data = load_mnist_train()?;
    let test_data = load_mnist_test()?;

    println!("Loaded {} training samples", train_data.nrows());

    // Create DBM (paper architecture)
    let mut dbm = DeepBoltzmannMachine::new(&[784, 500, 500, 2000], 0.01);
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    dbm.initialize_weights(&mut rng);

    println!("Created DBM with {} parameters", dbm.num_parameters());

    // Create solver (replace with your hardware solver)
    let solver = SimpleIsingSolver::with_seed(42);

    // Configure training
    let config = TrainingConfig {
        epochs: 100,
        batch_size: 100,
        cd_steps: 5,
        persistent: true,
        ising_config: IsingSolverConfig {
            num_steps: 1,
            temperature: 1.0,
            asynchronous: true,
            seed: Some(42),
        },
        print_every: 5,
    };

    // Train
    let mut trainer = DBMTrainer::with_seed(solver, config, 42);
    let stats = trainer.train(&mut dbm, &train_data)?;

    println!("\n{}", stats);

    // Evaluate
    let test_error = dbm.reconstruction_error(&test_data);
    println!("Test reconstruction error: {:.6}", test_error);

    // Save model
    save_model(&dbm, "dbm_mnist.model")?;

    Ok(())
}
```

### Example 2: Feature Learning for Classification

```rust
use ndarray::{Array2, Axis};

fn train_and_classify() -> Result<(), Box<dyn std::error::Error>> {
    let (train_data, train_labels) = load_labeled_data()?;
    let (test_data, test_labels) = load_test_data()?;

    // 1. Pre-train DBM unsupervised
    let mut dbm = DeepBoltzmannMachine::new(&[784, 500, 100], 0.01);
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    dbm.initialize_weights(&mut rng);

    let solver = SimpleIsingSolver::with_seed(42);
    let config = TrainingConfig {
        epochs: 50,
        batch_size: 100,
        cd_steps: 5,
        persistent: true,
        ..Default::default()
    };

    let mut trainer = DBMTrainer::with_seed(solver, config, 42);
    trainer.train(&mut dbm, &train_data)?;

    // 2. Extract features
    let train_features = extract_features(&mut dbm, &train_data);
    let test_features = extract_features(&mut dbm, &test_data);

    // 3. Train classifier on features
    let classifier = train_classifier(&train_features, &train_labels)?;

    // 4. Evaluate
    let accuracy = evaluate_classifier(&classifier, &test_features, &test_labels);
    println!("Classification accuracy: {:.2}%", accuracy * 100.0);

    Ok(())
}
```

### Example 3: Custom FPGA Solver

```rust
pub struct FPGAIsingSolver {
    device_path: String,
    handle: Option<DeviceHandle>,
}

impl FPGAIsingSolver {
    pub fn new(device_path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            device_path: device_path.to_string(),
            handle: None,
        })
    }

    fn connect(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        // Open device connection
        // self.handle = Some(open_fpga_device(&self.device_path)?);
        Ok(())
    }
}

impl IsingSolver for FPGAIsingSolver {
    fn sample(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_state: &Array1<i8>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<i8>> {
        // Ensure connected
        if self.handle.is_none() {
            self.connect()?;
        }

        // Your FPGA-specific implementation
        // 1. Transfer data to FPGA
        // 2. Configure and run
        // 3. Read results

        Ok(initial_state.clone()) // Placeholder
    }

    fn sample_mean_field(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_probs: &Array1<f64>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<f64>> {
        // FPGA mean-field implementation
        Ok(initial_probs.clone()) // Placeholder
    }

    fn name(&self) -> &str {
        "FPGAIsingSolver"
    }

    fn reset(&mut self) {
        // Reset FPGA state
    }
}

// Usage
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let solver = FPGAIsingSolver::new("/dev/fpga0")?;

    let config = TrainingConfig {
        epochs: 100,
        batch_size: 100,
        cd_steps: 10, // Can use more steps with hardware!
        ..Default::default()
    };

    let mut trainer = DBMTrainer::new(solver, config);
    // ... train as usual

    Ok(())
}
```

---

## Performance Optimization Checklist

- [ ] Use appropriate batch size (100-200 typical)
- [ ] Implement hardware Ising solver for large problems
- [ ] Use Persistent CD for better gradients
- [ ] Enable asynchronous updates in solver
- [ ] Use sparse matrices for large networks
- [ ] Profile and optimize data loading
- [ ] Consider mixed precision (f32 vs f64)
- [ ] Use parallel processing where possible
- [ ] Cache frequently accessed arrays
- [ ] Monitor memory usage

---

## Further Reading

- Original paper: Niazi et al., "Training Deep Boltzmann Networks with Sparse Ising Machines" (2024)
- Hinton, "Training Products of Experts by Minimizing Contrastive Divergence" (2002)
- Salakhutdinov & Hinton, "Deep Boltzmann Machines" (2009)
- [API Documentation](docs/)
- [GitHub Issues](https://github.com/yourusername/dbm_cosm/issues)

---

## Support

For questions or issues:
- Open an issue on GitHub
- Check the examples/ directory
- Review the test suite in src/
- Consult the API documentation

Happy training! 🚀
