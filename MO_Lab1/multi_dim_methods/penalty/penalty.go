package penalty

import "gonum.org/v1/gonum/mat"

func InternalPenalty(base func(mat.VecDense) float64, constraints []func(mat.VecDense) float64, lambda float64) func(mat.VecDense) float64 {
	if lambda == 0 {
		lambda = 1.0
	}

	return func(x mat.VecDense) float64 {
		penaltyValue := 0.0
		for _, constraint := range constraints {
			value := constraint(x)
			if value >= 0 {
				return 1e9
			}
			penaltyValue += 1.0 / (-value)
		}
		return base(x) + lambda*penaltyValue
	}
}

func ExternalPenalty(base func(mat.VecDense) float64, inequalities []func(mat.VecDense) float64, equalities []func(mat.VecDense) float64, lambda float64) func(mat.VecDense) float64 {
	if lambda == 0 {
		lambda = 1.0
	}

	return func(x mat.VecDense) float64 {
		penaltyValue := 0.0
		for _, ineq := range inequalities {
			v := ineq(x)
			if v > 0 {
				penaltyValue += v * v
			}
		}

		for _, eq := range equalities {
			v := eq(x)
			penaltyValue += v * v
		}

		return base(x) + lambda*penaltyValue
	}
}
