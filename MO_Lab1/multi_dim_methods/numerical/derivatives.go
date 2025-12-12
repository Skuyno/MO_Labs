package numerical

import "gonum.org/v1/gonum/mat"

const step = 1e-6

func CloneVec(v *mat.VecDense) *mat.VecDense {
	data := make([]float64, v.Len())
	for i := 0; i < v.Len(); i++ {
		data[i] = v.AtVec(i)
	}
	return mat.NewVecDense(v.Len(), data)
}

func Gradient(function func(mat.VecDense) float64, point *mat.VecDense) (*mat.VecDense, int) {
	n := point.Len()
	gradient := mat.NewVecDense(n, nil)
	measurements := 0

	for i := 0; i < n; i++ {
		forward := CloneVec(point)
		backward := CloneVec(point)

		forward.SetVec(i, forward.AtVec(i)+step)
		backward.SetVec(i, backward.AtVec(i)-step)

		fForward := function(*forward)
		fBackward := function(*backward)
		measurements += 2

		gradient.SetVec(i, (fForward-fBackward)/(2*step))
	}

	return gradient, measurements
}

func Hessian(function func(mat.VecDense) float64, point *mat.VecDense) (*mat.Dense, int) {
	n := point.Len()
	hessian := mat.NewDense(n, n, nil)
	measurements := 0

	baseValue := function(*point)
	measurements++

	for i := 0; i < n; i++ {
		forward := CloneVec(point)
		backward := CloneVec(point)

		forward.SetVec(i, forward.AtVec(i)+step)
		backward.SetVec(i, backward.AtVec(i)-step)

		fForward := function(*forward)
		fBackward := function(*backward)
		measurements += 2

		diag := (fForward - 2*baseValue + fBackward) / (step * step)
		hessian.Set(i, i, diag)

		for j := i + 1; j < n; j++ {
			p1 := CloneVec(point)
			p2 := CloneVec(point)
			p3 := CloneVec(point)
			p4 := CloneVec(point)

			p1.SetVec(i, p1.AtVec(i)+step)
			p1.SetVec(j, p1.AtVec(j)+step)

			p2.SetVec(i, p2.AtVec(i)+step)
			p2.SetVec(j, p2.AtVec(j)-step)

			p3.SetVec(i, p3.AtVec(i)-step)
			p3.SetVec(j, p3.AtVec(j)+step)

			p4.SetVec(i, p4.AtVec(i)-step)
			p4.SetVec(j, p4.AtVec(j)-step)

			f1 := function(*p1)
			f2 := function(*p2)
			f3 := function(*p3)
			f4 := function(*p4)
			measurements += 4

			value := (f1 - f2 - f3 + f4) / (4 * step * step)
			hessian.Set(i, j, value)
			hessian.Set(j, i, value)
		}
	}

	return hessian, measurements
}
