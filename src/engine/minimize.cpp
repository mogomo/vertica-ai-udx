#include "minimize.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vai {

bool Minimize(Function* function, double goal, const std::function<bool()>& stopped, Vector* start) {
  Vector& w = *start;
  const size_t m = w.size();
  Vector g(m), step(m), residual(m), direction(m), image(m), next(m);
  double value = function->Value(w);
  for (int round = 0;; round++) {
    function->Gradient(w, &g);
    double largest = 0;
    for (const double v : g) largest = std::max(largest, std::fabs(v));
    if (largest <= goal) return true;
    if (round == 100) throw std::runtime_error("the training did not converge");

    std::fill(step.begin(), step.end(), 0.0);
    for (size_t k = 0; k < m; k++) direction[k] = residual[k] = -g[k];
    double rr = Dot(residual.data(), residual.data(), m);
    const double enough = 1e-20 * rr;
    for (size_t c = 0; c < 2 * m + 50 && rr > enough; c++) {
      if (stopped()) return false;
      function->Curve(direction, &image);
      const double bend = Dot(direction.data(), image.data(), m);
      if (!(bend > 0)) break;  // rounding: the step is as good as it gets
      const double a = rr / bend;
      AddScaled(a, direction.data(), m, step.data());
      AddScaled(-a, image.data(), m, residual.data());
      const double old = rr;
      rr = Dot(residual.data(), residual.data(), m);
      for (size_t k = 0; k < m; k++) direction[k] = residual[k] + rr / old * direction[k];
    }

    // A full step, or a shorter one if the full one goes too far.
    const double slope = Dot(g.data(), step.data(), m);
    double scale = 1, reached = value;
    for (; scale > 1e-10; scale /= 2) {
      next = w;
      AddScaled(scale, step.data(), m, next.data());
      reached = function->Value(next);
      // The last term: near the minimum the gain is smaller than the rounding of the sum.
      if (reached <= value + 1e-4 * scale * slope + 1e-13 * std::fabs(value)) break;
    }
    if (scale <= 1e-10) throw std::runtime_error("the training did not converge");
    w = next;
    value = reached;
  }
}

}  // namespace vai
