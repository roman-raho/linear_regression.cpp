#include "matrix.h"
#include <algorithm>
#include <stdexcept>

Matrix::Matrix() : data() {}

// define the matrix shape using header file

Matrix::Matrix(std::size_t rows, std::size_t cols, double init)
{
  data = std::vector<std::vector<double>>(rows, std::vector<double>(cols, init));
}

// define function to return the number of rows

std::size_t Matrix::rows() const
{
  return data.size();
}

// define function to return number of columns (assuming columns are constant through rows)

std::size_t Matrix::cols() const
{
  return data.empty() ? 0 : data[0].size();
}

// function to access or edit (if & is present) the Matrix instance

double &Matrix::operator()(std::size_t r, std::size_t c)
{
  if (r >= rows() || c >= cols())
  {
    throw std::out_of_range("Matrix::operator(): index out of range, must provide an index in range");
  }
  return data[r][c];
}

double Matrix::operator()(std::size_t r, std::size_t c) const
{
  if (r >= rows() || c >= cols())
  {
    throw std::out_of_range("Matrix::operator(): index out of range, must provide an index in range");
  };
  return data[r][c];
}

// functions to edit matrices

Matrix Matrix::add(const Matrix &other) const
{
  if (rows() != other.rows() || cols() != other.cols())
  {
    throw std::runtime_error("Matrix::add: shapes dont match");
  }

  Matrix result(rows(), cols(), 0.0);

  for (std::size_t r = 0; r < rows(); ++r)
  {
    for (std::size_t c = 0; c < cols(); ++c)
    {
      result(r, c) = (*this)(r, c) + other(r, c);
    }
  }

  return result;
}

Matrix Matrix::sub(const Matrix &other) const
{
  if (rows() != other.rows() || cols() != other.cols())
  {
    throw std::runtime_error("Matrix::sub: shape mismatch");
  }

  Matrix result(rows(), cols(), 0.0);

  for (std::size_t r = 0; r < rows(); ++r)
  {
    for (std::size_t c = 0; c < cols(); ++c)
    {
      result(r, c) = (*this)(r, c) - other(r, c);
    }
  }

  return result;
}

Matrix Matrix::multiply(const Matrix &other) const
{
  if (cols() != other.rows())
  {
    throw std::runtime_error("Matrix::multiply: inner dimensions must match");
  }

  Matrix result(rows(), other.cols(), 0.0);

  for (std::size_t i = 0; i < rows(); ++i)
  {
    for (std::size_t k = 0; k < cols(); ++k)
    {
      double a_ik = (*this)(i, k);
      for (std::size_t j = 0; j < other.cols(); ++j)
      {
        result(i, j) += a_ik * other(k, j);
      }
    }
  }

  return result;
}

Matrix Matrix::transpose() const
{
  Matrix t_result(cols(), rows(), 0.0);

  for (std::size_t r = 0; r < rows(); ++r)
  {
    for (std::size_t c = 0; c < cols(); ++c)
    {
      t_result(c, r) = (*this)(r, c);
    }
  }

  return t_result;
}