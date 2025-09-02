#include "linear_regression.h"
#include <cmath>

LinearRegression::LinearRegression(std::size_t n_features, bool fit_intercept)
{
  n_features_ = n_features;
  fit_intercept_ = fit_intercept;

  std::size_t param_count;
  if (fit_intercept_)
  {
    param_count = n_features_ + 1;
  }
  else
  {
    param_count = n_features_;
  }

  theta_ = Matrix(param_count, 1, 0.0);
}

// updated for performance

void LinearRegression::train(const Matrix &X, const Matrix &y, std::size_t epochs, double learning_rate)
{
  Matrix X_aug = addBias(X);
  std::size_t m = X_aug.rows();
  std::size_t d = X_aug.cols();

  for (std::size_t epoch = 0; epoch < epochs; ++epoch)
  {

    std::vector<double> grad(d, 0.0);
    double loss = 0.0;

    for (std::size_t i = 0; i < m; ++i)
    {
      const double *xi = X_aug.row_ptr(i); // memory location of contiguous row i
      double pred = 0.0;
      for (std::size_t j = 0; j < d; ++j)
      {
        pred += xi[j] * theta_(j, 0);
      }

      const double r = pred - y(i, 0);

      loss += r * r;

      for (std::size_t j = 0; j < d; ++j)
      {
        grad[j] += r * xi[j];
      }
    }

    const double inv_m = 1.0 / static_cast<double>(m);
    for (std::size_t j = 0; j < d; ++j)
    {
      theta_(j, 0) -= learning_rate * (grad[j] * inv_m);
    }
    // old method that makes unnecessary copies
    // {
    //   Matrix y_hat = X_aug.multiply(theta_);
    //   Matrix residuals = y_hat.sub(y);
    //   Matrix X_T = X_aug.transpose();
    //   Matrix grad = X_T.multiply(residuals);
    //   grad = scale(grad, inv_m);

    //   std::size_t r = 0;
    //   while (r < theta_.rows())
    //   {
    //     double new_val = theta_(r, 0) - learning_rate * grad(r, 0);
    //     theta_(r, 0) = new_val;
    //     r = r + 1;
    //   }
    //   epoch += 1;
    // }
  }
}

Matrix LinearRegression::predict(const Matrix &X) const
{
  Matrix X_aug = addBias(X);
  Matrix y_hat = X_aug.multiply(theta_);
  return y_hat;
}

double LinearRegression::mse(const Matrix &X, const Matrix &y) const
{
  Matrix X_aug = addBias(X);
  Matrix residuals = X_aug.multiply(theta_).sub(y);
  double ss = sumOfSquares(residuals);
  double m = static_cast<double>(residuals.rows());
  double value = ss / m;
  return value;
}

double LinearRegression::r2(const Matrix &X, const Matrix &y) const
{
  Matrix y_hat = predict(X);
  Matrix res = y.sub(y_hat);

  double sum_y = 0.0;
  std::size_t i = 0;
  while (i < y.rows())
  {
    sum_y = sum_y + y(i, 0);
    i += 1;
  }

  double mean_y = sum_y / static_cast<double>(y.rows());
  double ss_res = sumOfSquares(res);

  double ss_tot = 0.0;
  i = 0;
  while (i < y.rows())
  {
    double d = y(i, 0) - mean_y;
    ss_tot = ss_tot + d * d;
    i = i + 1;
  }

  if (ss_tot == 0.0)
  {
    return 0.0;
  }

  double value = 1.0 - (ss_res / ss_tot);
  return value;
}

Matrix LinearRegression::addBias(const Matrix &X) const
{
  if (!fit_intercept_)
  {
    Matrix copy = X;
    return copy;
  }

  Matrix out(X.rows(), X.cols() + 1, 0.0);

  std::size_t r = 0;
  while (r < X.rows())
  {
    out(r, 0) = 1.0;
    r += 1;
  }

  r = 0;
  while (r < X.rows())
  {
    std::size_t c = 0;
    while (c < X.cols())
    {
      out(r, c + 1) = X(r, c);
      c += 1;
    }
    r += 1;
  }

  return out;
}

double LinearRegression::sumOfSquares(const Matrix &v)
{
  double s = 0.0;
  std::size_t i = 0;
  while (i < v.rows())
  {
    double val = v(i, 0);
    s = s + val * val;
    i += 1;
  }
  return s;
}

Matrix LinearRegression::scale(const Matrix &A, double s)
{
  Matrix out(A.rows(), A.cols(), 0.0);

  std::size_t r = 0;
  while (r < A.rows())
  {
    std::size_t c = 0;
    while (c < A.cols())
    {
      out(r, c) = s * A(r, c);
      c += 1;
    }
    r += 1;
  }

  return out;
}

const Matrix &LinearRegression::weights() const { return theta_; }
