#ifndef DATASET_H
#define DATASET_H

#include "matrix.h"
#include <string>
#include <vector>

class Dataset
{
public:
  explicit Dataset(const std::string &csvPath, bool hasHeader = true);

  std::size_t numSamples() const { return X_.rows(); }
  std::size_t numFeatures() const { return X_.cols(); }

  const Matrix &getX() const { return X_; }
  const Matrix &getY() const { return y_; }

  void normalizeFeatures(bool enabled = true);

  struct Split
  {
    Matrix X_train, y_train, X_test, y_test;
  };

  Split trainTestSplit(double trainRatio = 0.8, unsigned int seed = 42) const;

private:
  static std::vector<double>
  parseCsvLineToDoubles(const std::string &line);

  Matrix X_{0, 0, 0.0};
  Matrix y_{0, 1, 0.0};

  std::vector<double> means_;
  std::vector<double> stds_;
  bool normalized_ = false;
};

#endif