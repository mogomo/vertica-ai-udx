// Newton's method for a smooth convex function. Every step solves its linear equations with conjugate
// gradients, so no matrix is stored.
#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace vai {

using Vector = std::vector<double>;

inline double Dot(const double* a, const double* b, size_t n) {
  double sum = 0;
  for (size_t i = 0; i < n; i++) sum += a[i] * b[i];
  return sum;
}

inline void AddScaled(double scale, const double* x, size_t n, double* to) {
  for (size_t i = 0; i < n; i++) to[i] += scale * x[i];
}

class Function {
 public:
  virtual ~Function() = default;
  virtual double Value(const Vector& w) = 0;
  // Sets the gradient at w. Curve then belongs to this w.
  virtual void Gradient(const Vector& w, Vector* gradient) = 0;
  // Sets image to the matrix of second derivatives times direction.
  virtual void Curve(const Vector& direction, Vector* image) = 0;
};

// Starts at w and stops when no element of the gradient is larger than goal. Returns false if stopped() said
// true. Throws std::runtime_error if it does not converge.
bool Minimize(Function* function, double goal, const std::function<bool()>& stopped, Vector* w);

}  // namespace vai
