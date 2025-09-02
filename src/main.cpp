#include <iostream>
#include "dataset.h"
#include "linear_regression.h"
#include <algorithm>

int main()
{
  Dataset data("src/health_dataset.csv", true);
  data.normalizeFeatures(true);

  Dataset::Split split = data.trainTestSplit(0.8, 42);

  LinearRegression model(split.X_train.cols(), true);
  std::size_t epochs = 2000;
  double alpha = 0.01;

  model.train(split.X_train, split.y_train, epochs, alpha);

  double train_mse = model.mse(split.X_train, split.y_train);
  double test_r2 = model.r2(split.X_test, split.y_test);

  std::cout << "Train MSE: " << train_mse << "\n";
  std::cout << "Test R^2: " << test_r2 << "\n";

  Matrix y_pred = model.predict(split.X_test);
  std::size_t show = std::min<std::size_t>(5, y_pred.rows());
  std::cout << "\nSample predictions (first " << show << "): \n";
  for (std::size_t i = 00; i < show; ++i)
  {
    std::cout << "pred=" << y_pred(i, 0) << " true=" << split.y_test(i, 0) << "\n";
  }

  const Matrix &W = model.weights();
  std::cout << "\nWeights (theta):\n";
  for (std::size_t i = 0; i < W.rows(); ++i)
    std::cout << W(i, 0) << "\n";

  return 0;
}