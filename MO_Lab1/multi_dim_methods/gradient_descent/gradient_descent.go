package gradient_descent

import (
	"MO_LAB1/multi_dim_methods/numerical"
	"MO_LAB1/result_mul"

	"gonum.org/v1/gonum/mat"
)

func GradientDescent(result_func *result_mul.ResultMul, function func(mat.VecDense) float64, start mat.VecDense, eps float64, maxIteration int, step float64) *result_mul.ResultMul {
	result_func.ClearLen(start.Len())

	current := numerical.CloneVec(&start)
	measurements := 0
	iterations := 0

	for iterations < maxIteration {
		grad, gradMeasurements := numerical.Gradient(function, current)
		measurements += gradMeasurements

		direction := mat.NewVecDense(current.Len(), nil)
		direction.ScaleVec(-step, grad)

		next := mat.NewVecDense(current.Len(), nil)
		next.AddVec(current, direction)

		diff := mat.NewVecDense(current.Len(), nil)
		diff.SubVec(next, current)
		iterations++

		if mat.Norm(diff, 2) < 2*eps {
			current = next
			break
		}

		current = next
	}

	result_func.Result = *current
	result_func.Accuracy = eps
	result_func.Iterations = iterations
	result_func.CountMeasurements = measurements

	return result_func
}
