# Linear Regression from Scratch in C++

A pure C++ implementation of multiple linear regression for continuous prediction, built to understand machine learning algorithms at a fundamental level.

## Project Overview

This project implements multiple linear regression from scratch using only the C++ standard library. The goal is to predict continuous health outcomes (e.g., blood pressure) based on multiple physiological and lifestyle factors while exploring low-level optimization techniques.

## Features

- Custom matrix operations class
- CSV data loading and preprocessing
- Gradient descent optimization
- Multiple linear regression with 10-15 features
- Performance optimizations (cache-friendly operations, loop unrolling)

## Project Structure

```
linear_regression/
├── src/
│   ├── main.cpp              # Main program entry point
│   ├── matrix.cpp            # Matrix operations implementation
│   ├── matrix.h              # Matrix class header
│   ├── dataset.cpp           # CSV loading and data handling
│   ├── dataset.h             # Dataset class header
│   ├── linear_regression.cpp # Logistic regression implementation
│   └── linear_regression.h   # Model class header
├── data/
│   └── blood_pressure.csv    # Training dataset
├── Makefile                  # Build configuration
└── README.md                 # This file
```

## Development Timeline (8 Hours)

### Phase 1: Core Implementation (5 hours)

#### Hour 1: Matrix Operations
- [x] Matrix class with basic constructor/destructor
- [x] Matrix multiplication (naive implementation)
- [x] Matrix addition and subtraction
- [x] Matrix transpose
- [x] Element access operators

#### Hour 2: Data Loading
- [x] CSV parser for dataset loading
- [x] Data normalization/preprocessing
- [x] Train/test split functionality
- [x] Feature matrix (X) and label vector (y) separation

#### Hour 3: Linear Regression Core
- [x] Linear hypothesis function (θᵀx)
- [x] Mean squared error cost function
- [x] Gradient computation
- [x] Basic gradient descent implementation

#### Hour 4: Training Loop & Prediction
- [x] Model training with gradient descent
- [x] Prediction function for new samples
- [x] Mean squared error calculation
- [x] R-squared coefficient of determination

#### Hour 5: Integration & Testing
- [x] Main program that ties everything together
- [x] Load real dataset and train model
- [x] Debug memory issues and edge cases
- [x] Basic hyperparameter tuning

### Phase 2: Optimization (2 days)

#### Day 1: CSAPP Study
- [ ] Read Chapter 5: Optimizing Program Performance
- [ ] Read Chapter 6: The Memory Hierarchy
- [ ] Understand cache behavior and memory access patterns
- [ ] Learn about loop optimization techniques

#### Day 2: Performance Improvements
- [ ] Cache-friendly matrix multiplication (blocking)
- [ ] Loop unrolling for gradient computations
- [ ] Memory access pattern optimization
- [ ] Benchmark improvements with timing measurements

### Phase 3: Analysis & Documentation (1 day)

#### Performance Analysis
- [ ] Benchmark original vs optimized versions
- [ ] Profile cache hit rates and memory usage
- [ ] Document performance improvements
- [ ] Create visualization of optimization impact

## Build Instructions

```bash
# Compile the project
make

# Run the program
./linear_regression

# Clean build files
make clean
```

## Usage

```cpp
// Load dataset
Dataset data("data/blood_pressure.csv");

// Create and train model
LinearRegression model(data.getFeatureCount());
model.train(data.getX(), data.getY(), 1000, 0.01);

// Make predictions
double prediction = model.predict(testSample);
double r_squared = model.evaluate(testX, testY);
```

## Dataset

Using a synthetic blood pressure prediction dataset:
- **Features**: 12 physiological and lifestyle variables
  - Age (years)
  - BMI (body mass index)
  - Exercise hours per week
  - Sodium intake (mg/day)
  - Alcohol consumption (drinks/week)
  - Smoking status (0-3 scale)
  - Sleep hours per night
  - Stress level (1-10 scale)
  - Family history (0-2 scale)
  - Cholesterol level (mg/dL)
  - Heart rate (bpm)
  - Years of hypertension medication
- **Target**: Systolic blood pressure (mmHg) - continuous value 90-200
- **Size**: ~500 samples
- **Source**: Generated/synthetic dataset with realistic medical correlations

## Mathematical Foundation

### Multiple Linear Regression
- **Hypothesis**: h(x) = θ₀ + θ₁x₁ + θ₂x₂ + ... + θₙxₙ = θᵀx
- **Cost Function**: J(θ) = (1/2m) Σ(h(x⁽ⁱ⁾) - y⁽ⁱ⁾)²
- **Gradient**: ∇J(θ) = (1/m) Xᵀ(Xθ - y)
- **Normal Equation**: θ = (XᵀX)⁻¹Xᵀy (for comparison)

### Optimization Techniques
- **Cache Blocking**: Improve spatial locality in matrix operations
- **Loop Unrolling**: Reduce loop overhead in gradient calculations
- **Memory Layout**: Optimize data structures for better cache performance

## Performance Metrics

| Implementation | Training Time | Prediction Time | Cache Misses |
|---------------|---------------|-----------------|--------------|
| Naive         | TBD ms        | TBD ms          | TBD          |
| Optimized     | TBD ms        | TBD ms          | TBD          |
| Improvement   | TBD%          | TBD%            | TBD%         |

## Learning Outcomes

1. **Low-level Implementation**: Understanding how linear regression works without high-level libraries
2. **Performance Optimization**: Applying systems programming concepts to improve matrix operations
3. **Mathematical Foundations**: Implementing gradient descent and multiple regression from first principles
4. **Memory Management**: Working with custom matrix classes and avoiding memory leaks
5. **Statistical Understanding**: Computing R-squared, residuals, and regression diagnostics

## Future Improvements

- [ ] Add regularization (Ridge/Lasso regression)
- [ ] Implement normal equation solution for comparison
- [ ] Add polynomial features for non-linear relationships
- [ ] SIMD vectorization for matrix operations
- [ ] Statistical diagnostics (residual analysis, hypothesis testing)

## References

- *Computer Systems: A Programmer's Perspective* (Bryant & O'Hallaron)
- *Pattern Recognition and Machine Learning* (Bishop)
- UCI Machine Learning Repository
- Various optimization papers and benchmarks

---

**Note**: This is a learning project focused on understanding algorithms at a fundamental level rather than achieving state-of-the-art performance. Production use would benefit from established libraries like Eigen or BLAS.