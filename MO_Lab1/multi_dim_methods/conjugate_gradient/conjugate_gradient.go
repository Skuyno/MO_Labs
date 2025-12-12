package conjugate_gradient

import (
	"MO_LAB1/multi_dim_methods/numerical"
	"MO_LAB1/result_mul"

	"gonum.org/v1/gonum/mat"
)

func ConjugateGradient(result_func *result_mul.ResultMul, function func(mat.VecDense) float64, start mat.VecDense, eps float64, maxIteration int, step float64) *result_mul.ResultMul {
	result_func.ClearLen(start.Len())

	current := numerical.CloneVec(&start)
	measurements := 0

	grad, gradMeasurements := numerical.Gradient(function, current)
	measurements += gradMeasurements

	direction := mat.NewVecDense(current.Len(), nil)
	direction.ScaleVec(-1, grad)

	iterations := 0

	for iterations < maxIteration {
		scaledDirection := mat.NewVecDense(current.Len(), nil)
		scaledDirection.ScaleVec(step, direction)

		next := mat.NewVecDense(current.Len(), nil)
		next.AddVec(current, scaledDirection)

		diff := mat.NewVecDense(current.Len(), nil)
		diff.SubVec(next, current)
		iterations++

		if mat.Norm(diff, 2) < 2*eps {
			current = next
			break
		}

		prevGrad := grad
		grad, gradMeasurements = numerical.Gradient(function, next)
		measurements += gradMeasurements

		numerator := mat.Dot(grad, grad)
		denominator := mat.Dot(prevGrad, prevGrad)
		omega := 0.0
		if denominator != 0 {
			omega = numerator / denominator
		}

		direction.ScaleVec(omega, direction)
		negativeGrad := mat.NewVecDense(current.Len(), nil)
		negativeGrad.ScaleVec(-1, grad)
		direction.AddVec(direction, negativeGrad)

		current = next
	}

	result_func.Result = *current
	result_func.Accuracy = eps
	result_func.Iterations = iterations
	result_func.CountMeasurements = measurements

	return result_func
}
