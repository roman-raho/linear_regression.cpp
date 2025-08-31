#ifndef LINEAR_REGRESSION_H
#define LINEAR_REGRESSION_H

#include <cstddef>
#include "matrix.h"

class LinearRegression
{
public:
  explicit LinearRegression(std::size_t n_features, bool fit_intercept = true);

  void train(const Matrix &X, const Matrix &y,
             std::size_t epochs, double learning_rate);

  Matrix predict(const Matrix &X) const;

  double mse(const Matrix &X, const Matrix &y) const;
  double r2(const Matrix &X, const Matrix &y) const;

  const Matrix &weights() const;

private:
  Matrix addBias(const Matrix &X) const;
  static double sumOfSquares(const Matrix &v);

  static Matrix scale(const Matrix &A, double s);

private:
  std::size_t n_features_;
  bool fit_intercept_;
  Matrix theta_;
};

#endif