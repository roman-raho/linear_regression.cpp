#include "matrix.h"
#include <algorithm>
#include <stdexcept>

Matrix::Matrix() : nrows(0), ncols(0), data() {}

// define the matrix shape using header file

Matrix::Matrix(std::size_t rows, std::size_t cols, double init)
    : nrows(rows), ncols(cols), data(rows * cols, init) {}

// define function to return the number of rows

// unneeded as we now store 2d array so have predefined rows + cols

// std::size_t Matrix::rows() const
// {
//   return data.size();
// }

// define function to return number of columns (assuming columns are constant through rows)

// std::size_t Matrix::cols() const
// {
//   return data.empty() ? 0 : data[0].size();
// }

// function to access or edit (if & is present) the Matrix instance

double &Matrix::operator()(std::size_t r, std::size_t c)
{
  if (r >= nrows || c >= ncols)
  {
    throw std::out_of_range("Matrix::operator(): index out of range, must provide an index in range");
  }

  return data[r * ncols + c];
}

double Matrix::operator()(std::size_t r, std::size_t c) const
{
  if (r >= nrows || c >= ncols)
  {
    throw std::out_of_range("Matrix::operator(): index out of range, must provide an index in range");
  };
  return data[r * ncols + c];
}

// new row pointer helpers

double *Matrix::row_ptr(std::size_t r)
{
  if (r >= nrows)
  {
    throw std::out_of_range("Matrix::row_ptr(): row out of range");
  }
  return &data[r * ncols];
}

const double *Matrix::row_ptr(std::size_t r) const
{
  if (r >= nrows)
  {
    throw std::out_of_range("Matrix::row_ptr(): row out of range");
  }
  return &data[r * ncols];
}

// functions to edit matrices

Matrix Matrix::add(const Matrix &other) const
{
  if (nrows != other.rows() || ncols != other.cols())
  {
    throw std::runtime_error("Matrix::add: shapes dont match");
  }

  Matrix result(nrows, ncols, 0.0);

  for (std::size_t r = 0; r < nrows; ++r)
  {
    for (std::size_t c = 0; c < ncols; ++c)
    {
      result(r, c) = (*this)(r, c) + other(r, c);
    }
  }

  return result;
}

Matrix Matrix::sub(const Matrix &other) const
{
  if (nrows != other.rows() || ncols != other.cols())
  {
    throw std::runtime_error("Matrix::sub: shape mismatch");
  }

  Matrix result(nrows, ncols, 0.0);

  for (std::size_t r = 0; r < nrows; ++r)
  {
    for (std::size_t c = 0; c < ncols; ++c)
    {
      result(r, c) = (*this)(r, c) - other(r, c);
    }
  }

  return result;
}

Matrix Matrix::multiply(const Matrix &other) const
{
  if (ncols != other.rows())
  {
    throw std::runtime_error("Matrix::multiply: inner dimensions must match");
  }

  Matrix result(nrows, other.cols(), 0.0);

  for (std::size_t i = 0; i < nrows; ++i)
  {
    for (std::size_t k = 0; k < ncols; ++k)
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
  Matrix t_result(ncols, nrows, 0.0);

  for (std::size_t r = 0; r < nrows; ++r)
  {
    for (std::size_t c = 0; c < ncols; ++c)
    {
      t_result(c, r) = (*this)(r, c);
    }
  }

  return t_result;
}