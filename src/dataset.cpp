#include "dataset.h"
#include <fstream>
#include <sstream>
#include <random>
#include <cmath>
#include <algorithm>

std::vector<double> Dataset::parseCsvLineToDoubles(const std::string &line)
{
  std::vector<double> values;
  std::stringstream ss(line);
  std::string cell;

  while (std::getline(ss, cell, ','))
  {
    values.push_back(std::stod(cell));
  }

  return values;
}

Dataset::Dataset(const std::string &csvPath, bool hasHeader)
{
  std::ifstream fin(csvPath);
  std::string line;

  if (hasHeader)
  {
    std::getline(fin, line);
  }

  std::vector<std::vector<double>> features;
  std::vector<double> targets;

  while (std::getline(fin, line))
  {
    auto vals = parseCsvLineToDoubles(line);

    double y = vals.back();
    vals.pop_back();

    features.push_back(vals);
    targets.push_back(y);
  };

  std::size_t m = features.size();
  std::size_t n = features[0].size();

  X_ = Matrix(m, n, 0.0);
  y_ = Matrix(m, 1, 0.0);

  for (std::size_t r = 0; r < m; ++r)
  {
    for (std::size_t c = 0; c < n; ++c)
    {
      X_(r, c) = features[r][c];
    }
    y_(r, 0) = targets[r];
  }
}

void Dataset::normalizeFeatures(bool enabled)
{
  if (!enabled || normalized_)
    return;

  std::size_t m = X_.rows();
  std::size_t n = X_.cols();

  means_.assign(n, 0.0);
  stds_.assign(n, 0.0);

  for (std::size_t c = 0; c < n; ++c)
  {
    double s = 0.0;
    for (std::size_t r = 0; r < m; ++r)
    {
      s += X_(r, c);
    }
    means_[c] = s / static_cast<double>(m);
  }

  for (std::size_t c = 0; c < n; ++c)
  {
    double var = 0.0;
    for (std::size_t r = 0; r < m; ++r)
    {
      double d = X_(r, c) - means_[c];
      var += pow(d, 2);
    }
    double sd = sqrt(var / static_cast<double>(m));
    stds_[c] = (sd == 0.0 ? 1.0 : sd);
  }

  for (std::size_t r = 0; r < m; ++r)
    for (std::size_t c = 0; c < n; ++c)
      X_(r, c) = (X_(r, c) - means_[c]) / stds_[c];

  normalized_ = true;
}

Dataset::Split Dataset::trainTestSplit(double trainRatio, unsigned int seed) const
{
  std::size_t m = X_.rows();
  std::size_t n = X_.cols();
  std::size_t trainCount = static_cast<std::size_t>(trainRatio * m);

  std::vector<std::size_t> idx(m);
  for (std::size_t i = 0; i < m; ++i)
    idx[i] = i;

  std::mt19937 rng(seed);
  std::shuffle(idx.begin(), idx.end(), rng);

  Dataset::Split out{
      Matrix(trainCount, n, 0.0),
      Matrix(trainCount, 1, 0.0),
      Matrix(m - trainCount, n, 0.0),
      Matrix(m - trainCount, 1, 0.0)};

  for (std::size_t t = 0; t < trainCount; ++t)
  {
    std::size_t r = idx[t];
    for (std::size_t c = 0; c < n; ++c)
      out.X_train(t, c) = X_(r, c);
    out.y_train(t, 0) = y_(r, 0);
  }

  for (std::size_t t = trainCount; t < m; ++t)
  {
    std::size_t r = idx[t];
    std::size_t k = t - trainCount;
    for (std::size_t c = 0; c < n; ++c)
      out.X_test(k, c) = X_(r, c);
    out.y_test(k, 0) = y_(r, 0);
  }

  return out;
}
