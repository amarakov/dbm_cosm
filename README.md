# DBM-COSM: Deep Boltzmann Machines with Custom Ising Solver Machines

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE)

A Rust implementation of the algorithm from the paper:

> **"Training Deep Boltzmann Networks with Sparse Ising Machines"**
> Shaila Niazi, Shuvro Chowdhury, Navid Anjum Aadit, et al.
> *Nature Electronics*, vol. 7, pages 610-619 (2024)
> [arXiv:2303.10728](https://arxiv.org/abs/2303.10728)

This crate provides a flexible framework for training Deep Boltzmann Machines (DBMs) using custom Ising machine solvers, allowing you to plug in your own hardware or software Ising solver implementations.

## Features

- 🔌 **Pluggable Ising Solver Interface**: Bring your own Ising machine (FPGA, GPU, quantum, etc.)
- 🧠 **Deep Boltzmann Machine Implementation**: Multi-layer generative model with full DBM structure
- 📊 **Contrastive Divergence Training**: CD-k and Persistent CD (PCD-k) algorithms
- ⚡ **Sparse & Efficient**: Support for sparse coupling matrices for large-scale problems
- 🎯 **Reference Implementation**: CPU-based SimpleIsingSolver for testing and comparison
- 📈 **Training Statistics**: Track reconstruction error, free energy, and timing

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
dbm_cosm = "0.1.0"
```

Or clone and build from source:

```bash
git clone https://github.com/yourusername/dbm_cosm.git
cd dbm_cosm
cargo build --release
```

## Quick Start

```rust
use dbm_cosm::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use ndarray::Array2;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Create a DBM with your desired architecture
    let mut dbm = DeepBoltzmannMachine::new(&[784, 500, 1000], 0.01);
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    dbm.initialize_weights(&mut rng);

    // 2. Create an Ising solver (use SimpleIsingSolver or your custom implementation)
    let solver = SimpleIsingSolver::with_seed(42);

    // 3. Configure training
    let config = TrainingConfig {
        epochs: 100,
        batch_size: 100,
        cd_steps: 1,
        persistent: false,
        ..Default::default()
    };

    // 4. Create trainer and train
    let mut trainer = DBMTrainer::new(solver, config);

    // Load your training data (e.g., MNIST)
    let training_data: Array2<f64> = load_your_data();

    let stats = trainer.train(&mut dbm, &training_data)?;
    println!("{}", stats);

    Ok(())
}
```

## Architecture Overview

### Components

1. **IsingSolver Trait**: Interface for pluggable Ising machine implementations
   - `sample()`: Perform Gibbs sampling with the Ising model
   - `sample_mean_field()`: Mean-field approximation sampling
   - `energy()`: Compute configuration energy

2. **DeepBoltzmannMachine**: The DBM structure
   - Multiple layers of binary stochastic units
   - Weight matrices between adjacent layers
   - Bias vectors for each layer

3. **DBMTrainer**: Training algorithm implementation
   - Contrastive Divergence (CD-k)
   - Persistent Contrastive Divergence (PCD-k)
   - Mini-batch training with momentum

4. **SimpleIsingSolver**: Reference CPU implementation
   - Asynchronous and synchronous Gibbs sampling
   - Mean-field updates
   - Suitable for small to medium problems

## Implementing a Custom Ising Solver

To use your own Ising machine (hardware or software), implement the `IsingSolver` trait:

```rust
use dbm_cosm::prelude::*;
use ndarray::{Array1, Array2};

struct MyCustomIsingSolver {
    // Your hardware/software specific fields
}

impl IsingSolver for MyCustomIsingSolver {
    fn sample(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_state: &Array1<i8>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<i8>> {
        // 1. Transfer couplings (J) and biases (h) to your device
        // 2. Set initial spin configuration
        // 3. Run Ising solver for config.num_steps iterations
        // 4. Read back final state
        // 5. Return as Array1<i8> with values 0 or 1

        todo!("Implement your Ising machine interface")
    }

    fn sample_mean_field(
        &mut self,
        couplings: &Array2<f64>,
        biases: &Array1<f64>,
        initial_probs: &Array1<f64>,
        config: &IsingSolverConfig,
    ) -> IsingSolverResult<Array1<f64>> {
        // Implement mean-field sampling (optional but recommended)
        todo!("Implement mean-field approximation")
    }

    fn name(&self) -> &str {
        "MyCustomIsingSolver"
    }

    fn reset(&mut self) {
        // Reset solver state (useful for PCD)
    }
}
```

### Example Hardware Interfaces

**FPGA-based Ising Machine:**
```rust
struct FPGAIsingSolver {
    device: FPGADevice,
    buffer: DeviceBuffer,
}

impl IsingSolver for FPGAIsingSolver {
    fn sample(&mut self, couplings: &Array2<f64>, ...) -> IsingSolverResult<Array1<i8>> {
        self.buffer.write_couplings(couplings)?;
        self.buffer.write_biases(biases)?;
        self.device.run(config.num_steps)?;
        let state = self.buffer.read_state()?;
        Ok(state)
    }
    // ... implement other methods
}
```

**GPU-accelerated Solver:**
```rust
struct GPUIsingSolver {
    context: CudaContext,
    kernel: CudaKernel,
}

impl IsingSolver for GPUIsingSolver {
    fn sample(&mut self, couplings: &Array2<f64>, ...) -> IsingSolverResult<Array1<i8>> {
        let d_couplings = self.context.copy_to_device(couplings)?;
        let d_state = self.kernel.gibbs_sampling(d_couplings, config.num_steps)?;
        Ok(d_state.to_host())
    }
    // ... implement other methods
}
```

## Algorithm Details

### Contrastive Divergence (CD-k)

The training uses the CD-k algorithm:

1. **Positive Phase**: Clamp visible units to data, infer hidden units
2. **Negative Phase**: Run k steps of Gibbs sampling
3. **Update**: Adjust weights based on the difference in statistics

Weight update rule:
```
Δw_ij = η * (⟨v_i h_j⟩_data - ⟨v_i h_j⟩_model)
```

where:
- `η` is the learning rate
- `⟨·⟩_data` is the expectation under the data distribution
- `⟨·⟩_model` is the expectation under the model distribution (after k Gibbs steps)

### Ising Model Formulation

The energy function for the Ising model:
```
E = -Σ_ij J_ij s_i s_j - Σ_i h_i s_i
```

where:
- `J_ij` are the couplings (weights) between units i and j
- `h_i` are the local fields (biases) for unit i
- `s_i ∈ {0, 1}` are the binary states

## Examples

### Basic Training

```bash
cargo run --example mnist_dbm
```

This runs a complete training example with synthetic data. For real MNIST training, replace the data loading function.

### Custom Architecture

```rust
// Small network for quick testing
let dbm = DeepBoltzmannMachine::new(&[784, 100, 50], 0.01);

// Architecture from the paper
let dbm = DeepBoltzmannMachine::new(&[784, 500, 500, 2000], 0.01);

// Deep architecture
let dbm = DeepBoltzmannMachine::new(&[784, 1000, 1000, 1000, 2000], 0.005);
```

### Hyperparameter Tuning

```rust
let config = TrainingConfig {
    epochs: 200,
    batch_size: 100,
    cd_steps: 10,              // CD-10 for better gradients
    persistent: true,          // Use PCD for faster convergence
    ising_config: IsingSolverConfig {
        num_steps: 1,
        temperature: 1.0,
        asynchronous: true,    // Faster than synchronous
        seed: Some(42),
    },
    print_every: 10,
};
```

## Performance Considerations

### Hardware Ising Machines

The paper demonstrates that hardware Ising machines can achieve:
- **50-64 billion p-bit flips per second** on FPGA
- **CD-n with n up to 10 million** (far beyond software capabilities)
- **Sparse connectivity**: ~30,000 parameters vs 3.25M in dense software RBMs

### Software SimpleIsingSolver

The included `SimpleIsingSolver` is suitable for:
- ✅ Prototyping and testing
- ✅ Small to medium networks (< 10,000 units)
- ✅ Verification and benchmarking
- ❌ Large-scale production training (use hardware solver)

## Testing

Run the test suite:

```bash
cargo test
```

Run with output:

```bash
cargo test -- --nocapture
```

Run specific tests:

```bash
cargo test ising_solver
cargo test dbm
cargo test training
```

## Benchmarking

```bash
cargo bench
```

## Paper Implementation Notes

This implementation follows the methodology from the paper:

- ✅ Deep Boltzmann Machine structure with multiple hidden layers
- ✅ Contrastive Divergence (CD-k) training algorithm
- ✅ Sparse coupling matrix support
- ✅ Asynchronous p-bit updates (via IsingSolver config)
- ✅ Pluggable Ising machine interface for hardware acceleration

The architecture and hyperparameters can be adjusted to match the paper's configurations:
- MNIST: 784 visible, 500-500-2000 hidden
- Fashion-MNIST: similar architecture
- CIFAR-10: reduced/adapted for color images

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. Areas of interest:

- Additional Ising solver implementations (GPU, quantum, etc.)
- More sophisticated training algorithms
- Dataset loaders (MNIST, Fashion-MNIST, CIFAR-10)
- Benchmarking suite
- Documentation improvements

## License

This project is licensed under either of:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.

## Citation

If you use this implementation in your research, please cite the original paper:

```bibtex
@article{niazi2024training,
  title={Training deep Boltzmann networks with sparse Ising machines},
  author={Niazi, Shaila and Chowdhury, Shuvro and Aadit, Navid Anjum and others},
  journal={Nature Electronics},
  volume={7},
  pages={610--619},
  year={2024},
  publisher={Nature Publishing Group}
}
```

## Acknowledgments

- Original paper: Niazi et al., "Training Deep Boltzmann Networks with Sparse Ising Machines"
- The restricted Boltzmann machine and contrastive divergence algorithm by Geoffrey Hinton
- The ndarray crate for efficient array operations

## References

1. Niazi, S., et al. (2024). "Training deep Boltzmann networks with sparse Ising machines." *Nature Electronics*, 7, 610-619.
2. Hinton, G. E., & Salakhutdinov, R. R. (2006). "Reducing the dimensionality of data with neural networks." *Science*, 313(5786), 504-507.
3. Salakhutdinov, R., & Hinton, G. (2009). "Deep boltzmann machines." *AISTATS*, 1(3), 448-455.
4. Hinton, G. E. (2002). "Training products of experts by minimizing contrastive divergence." *Neural computation*, 14(8), 1771-1800.

## Support

For questions, issues, or feature requests, please open an issue on GitHub.
