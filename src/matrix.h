#ifndef MATRIX_H
#define MATRIX_H

#include <vector>
#include <iostream>
#include <cstddef>
#include <stdexcept>

class Matrix
{
private:
  std::vector<std::vector<double>> data;

public:
  Matrix();
  Matrix(std::size_t rows, std::size_t cols, double init = 0.0); // defines the shape of the matrix, rows*columsn and inside each item there are data of type double

  std::size_t rows() const; // defines the function you can call to see how many rows there are
  std::size_t cols() const; // defines the function you can call to see how many columns there are

  double &operator()(std::size_t r, std::size_t c);      // defines what happens when you call Matrix name (e.g. A) A(x,y)
  double operator()(std::size_t r, std::size_t c) const; // defines what happens same but read only

  Matrix add(const Matrix &other) const;      // defines a function associated with Matrix, wehn you call add you can add two matrixes
  Matrix sub(const Matrix &other) const;      // defines same but subtraction
  Matrix multiply(const Matrix &other) const; // defines same but multiply
  Matrix transpose() const;                   // flips rows and columns
};

#endif