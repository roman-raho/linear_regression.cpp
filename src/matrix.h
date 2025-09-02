#ifndef MATRIX_H
#define MATRIX_H

#include <vector>
#include <iostream>
#include <cstddef>
#include <stdexcept>

class Matrix
{
private:
  // std::vector<std::vector<double>> data; - changed for stack
  std::size_t nrows, ncols;
  std::vector<double> data; // data is now not stored in a 3d array (where each row would point to a seperate heap buffer)
  // data is stored in a contiguous array - all under the same heap buffer (same location) so can be accessed sequentially (quicker) as its already at the correct memory location

public:
  Matrix();
  Matrix(std::size_t rows, std::size_t cols, double init = 0.0); // defines the shape of the matrix, rows*columsn and inside each item there are data of type double

  std::size_t rows() const { return nrows; }; // defines the function you can call to see how many rows there are
  std::size_t cols() const { return ncols; }; // defines the function you can call to see how many columns there are

  double &operator()(std::size_t r, std::size_t c);      // defines what happens when you call Matrix name (e.g. A) A(x,y)
  double operator()(std::size_t r, std::size_t c) const; // defines what happens same but read only

  double *row_ptr(std::size_t r); // will be used to determine the position of things in the newly updated 2d storage format
  const double *row_ptr(std::size_t r) const;

  Matrix add(const Matrix &other) const;      // defines a function associated with Matrix, wehn you call add you can add two matrixes
  Matrix sub(const Matrix &other) const;      // defines same but subtraction
  Matrix multiply(const Matrix &other) const; // defines same but multiply
  Matrix transpose() const;                   // flips rows and columns
};

#endif