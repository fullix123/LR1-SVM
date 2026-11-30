import time
import numpy as np

# Матрица коэффициентов системы
A = np.array([
    [11.72, -2.15, 1.26, 0.91],
    [1.33, 12.84, -1.48, 2.17],
    [-1.74, 1.21, 10.96, 1.58],
    [2.03, -1.16, 0.87, 13.41],
], dtype=float)

# Вектор свободных членов
b = np.array([12.84, 19.63, 13.47, 21.35], dtype=float)
n = len(b)

print("Исходная матрица A:")
print(A)

print("\nВектор правых частей b:")
print(b)

# Решение системы средствами NumPy
xlib = np.linalg.solve(A, b)

print("\nКонтрольное решение NumPy:")
print(xlib)

print("\nОпределитель матрицы A:")
print(np.linalg.det(A))

print("\nЧисло обусловленности матрицы A:")
print(np.linalg.cond(A))


# Функция вычисления нормы невязки
def residual_norm(A, xmethod, b):
    return np.linalg.norm(A @ xmethod - b)


# Функция сравнения с библиотечным решением
def diff_from_lib(xmethod, xlib):
    return np.linalg.norm(xmethod - xlib)


# Относительная ошибка относительно библиотечного решения
def rel_diff(xmethod, xlib):
    return np.linalg.norm(xmethod - xlib) / np.linalg.norm(xlib)


# Метод Гаусса с выбором ведущего элемента
def gauss_method(A, b):
    a = A.astype(float).copy()
    b_vec = b.astype(float).copy()
    n = len(b_vec)

    # Прямой ход
    for k in range(n - 1):
        # Выбираем главный элемент в текущем столбце среди необработанных строк
        max_row = k + np.argmax(np.abs(a[k:n, k]))

        # Меняем строки местами в матрице A и векторе b
        if max_row != k:
            a[[k, max_row]] = a[[max_row, k]]
            b_vec[[k, max_row]] = b_vec[[max_row, k]]

        if abs(a[k, k]) < 1e-15:
            raise ValueError("Матрица вырождена или близка к вырожденной")

        # Исключаем неизвестные из нижних строк
        for i in range(k + 1, n):
            m = a[i, k] / a[k, k]
            a[i, k + 1:n] -= m * a[k, k + 1:n]
            b_vec[i] -= m * b_vec[k]
            a[i, k] = 0.0

    if abs(a[n - 1, n - 1]) < 1e-15:
        raise ValueError("Матрица вырождена или близка к вырожденной")

    # Обратный ход
    xmethod = np.zeros(n)
    for k in range(n - 1, -1, -1):
        xmethod[k] = (
            b_vec[k] - np.dot(a[k, k + 1:n], xmethod[k + 1:n])
        ) / a[k, k]

    return xmethod


# Решение методом Гаусса
x_gauss = gauss_method(A, b)

print("\nРешение методом Гаусса:")
print(x_gauss)
print("Норма невязки:")
print(residual_norm(A, x_gauss, b))
print("Отклонение от NumPy:")
print(diff_from_lib(x_gauss, xlib))
print("Относительная ошибка:")
print(rel_diff(x_gauss, xlib))


# Проверка диагонального преобладания
def check_diagonal(A):
    n = A.shape[0]
    result = True

    print("\nПроверка диагонального преобладания:")
    for i in range(n):
        diagonal = abs(A[i, i])
        sum_other = np.sum(np.abs(A[i])) - diagonal
        row_result = diagonal > sum_other
        print(f"Строка {i + 1}: {diagonal:.2f} > {sum_other:.2f} — {row_result}")
        if not row_result:
            result = False

    return result


diagonal_dominance = check_diagonal(A)
print("\nЕсть строгое диагональное преобладание:", diagonal_dominance)


# Построение матрицы итераций и вектора c
def build_B_c(A, b):
    n = len(b)
    B = np.zeros((n, n))
    c = np.zeros(n)

    for i in range(n):
        c[i] = b[i] / A[i, i]
        for j in range(n):
            if i != j:
                B[i, j] = -A[i, j] / A[i, i]

    return B, c


# Вычисление спектрального радиуса матрицы B
def spectral_radius(B):
    eigenvalues = np.linalg.eigvals(B)
    return np.max(np.abs(eigenvalues))


B, c = build_B_c(A, b)
rho = spectral_radius(B)

print("\nМатрица итераций B:")
print(B)
print("\nВектор c:")
print(c)
print("\nСпектральный радиус матрицы B:")
print(rho)
print("Условие сходимости rho(B) < 1:", rho < 1)


# Метод простой итерации
def simple_iteration(A, b, x0, eps, max_iter=1000, verbose=False):
    B, c = build_B_c(A, b)
    x = x0.astype(float).copy()

    for k in range(1, max_iter + 1):
        x_new = B @ x + c
        error = np.linalg.norm(x_new - x)

        if verbose:
            print(f"\nk = {k}")
            print("x =", x_new)
            print("epsilon_k =", error)

        if error < eps:
            return x_new, k, True

        x = x_new

    print("Критерий остановки не выполнен за", max_iter, "итераций")
    return x, max_iter, False


# Метод Зейделя
def seidel_method(A, b, x0, eps, max_iter=1000, verbose=False):
    n = len(b)
    x = x0.astype(float).copy()

    for k in range(1, max_iter + 1):
        x_old = x.copy()

        for i in range(n):
            # Используем уже обновлённые значения текущей итерации
            sum1 = np.dot(A[i, :i], x[:i])
            # Используем значения с предыдущей итерации
            sum2 = np.dot(A[i, i + 1:], x_old[i + 1:])
            x[i] = (b[i] - sum1 - sum2) / A[i, i]

        error = np.linalg.norm(x - x_old)

        if verbose:
            print(f"\nk = {k}")
            print("x =", x)
            print("epsilon_k =", error)

        if error < eps:
            return x, k, True

    print("Критерий остановки не выполнен за", max_iter, "итераций")
    return x, max_iter, False


# Проверка итерационных методов при x0 = 0 и eps = 1e-6
x0 = np.zeros(n)
eps = 1e-6

x_iter, iter_count, iter_ok = simple_iteration(A, b, x0, eps)
print("\nРешение методом простой итерации:")
print(x_iter)
print("Количество итераций:", iter_count)
print("Норма невязки:", residual_norm(A, x_iter, b))
print("Отклонение от NumPy:", diff_from_lib(x_iter, xlib))
print("Относительная ошибка:", rel_diff(x_iter, xlib))
print("Точность достигнута:", iter_ok)

x_seidel, seidel_count, seidel_ok = seidel_method(A, b, x0, eps)
print("\nРешение методом Зейделя:")
print(x_seidel)
print("Количество итераций:", seidel_count)
print("Норма невязки:", residual_norm(A, x_seidel, b))
print("Отклонение от NumPy:", diff_from_lib(x_seidel, xlib))
print("Относительная ошибка:", rel_diff(x_seidel, xlib))
print("Точность достигнута:", seidel_ok)

# Вывод процесса итераций
print("\nПроцесс метода простой итерации:")
simple_iteration(A, b, x0, eps, verbose=True)

print("\nПроцесс метода Зейделя:")
seidel_method(A, b, x0, eps, verbose=True)

# Исследование влияния начального приближения
initial_guesses = [
    ("Нулевое", np.zeros(n)),
    ("Из единиц", np.ones(n)),
    ("Произвольное", np.array([50.0, -30.0, 80.0, -100.0])),
]

print("\nИсследование начальных приближений:")
print("\nМетод простой итерации:")
for name, x_start in initial_guesses:
    xmethod, iterations, converged = simple_iteration(A, b, x_start, eps)
    print("\nНачальное приближение:", name)
    print("Решение:", xmethod)
    print("Количество итераций:", iterations)
    print("Точность достигнута:", converged)
    print("Норма невязки:", residual_norm(A, xmethod, b))
    print("Отклонение от NumPy:", diff_from_lib(xmethod, xlib))

print("\nМетод Зейделя:")
for name, x_start in initial_guesses:
    xmethod, iterations, converged = seidel_method(A, b, x_start, eps)
    print("\nНачальное приближение:", name)
    print("Решение:", xmethod)
    print("Количество итераций:", iterations)
    print("Точность достигнута:", converged)
    print("Норма невязки:", residual_norm(A, xmethod, b))
    print("Отклонение от NumPy:", diff_from_lib(xmethod, xlib))


# Функция замера среднего времени выполнения
def run_timed(method, A, b, x0, eps, repeats=100):
    start = time.perf_counter()
    for _ in range(repeats):
        result = method(A, b, x0, eps)
    finish = time.perf_counter()
    average_time = (finish - start) / repeats * 1000
    return average_time, result


# Исследование влияния точности
eps_values = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
x_start = np.zeros(n)

print("\nИсследование точности метода простой итерации:")
for e in eps_values:
    time_ms, result = run_timed(simple_iteration, A, b, x_start, e)
    xmethod, iterations, converged = result
    print("\nТочность:", e)
    print("Количество итераций:", iterations)
    print("Точность достигнута:", converged)
    print("Норма невязки:", residual_norm(A, xmethod, b))
    print("Отклонение от NumPy:", diff_from_lib(xmethod, xlib))
    print("Время выполнения:", time_ms, "мс")

print("\nИсследование точности метода Зейделя:")
for e in eps_values:
    time_ms, result = run_timed(seidel_method, A, b, x_start, e)
    xmethod, iterations, converged = result
    print("\nТочность:", e)
    print("Количество итераций:", iterations)
    print("Точность достигнута:", converged)
    print("Норма невязки:", residual_norm(A, xmethod, b))
    print("Отклонение от NumPy:", diff_from_lib(xmethod, xlib))
    print("Время выполнения:", time_ms, "мс")


# Оценка количества арифметических операций метода Гаусса
def gauss_operations(n):
    forward_operations = 0
    for k in range(n - 1):
        for i in range(k + 1, n):
            forward_operations += 1          # деление m = a[i, k] / a[k, k]
            forward_operations += n - k - 1  # умножения в строке матрицы
            forward_operations += 1          # умножение для правой части

    backward_operations = 0
    for k in range(n - 1, -1, -1):
        backward_operations += n - k - 1     # умножения при вычислении суммы
        backward_operations += 1             # деление на диагональный элемент

    return forward_operations, backward_operations


forward_ops, backward_ops = gauss_operations(n)

print("\nОценка арифметических операций метода Гаусса:")
print("Прямой ход (умножения и деления):", forward_ops)
print("Обратный ход (умножения и деления):", backward_ops)
print("Всего умножений и делений:", forward_ops + backward_ops)
print("Сложения и вычитания в подсчёте не учитывались.")

simple_operations = n ** 2
print("\nОценка операций метода простой итерации:")
print("Умножений при вычислении B @ x за одну итерацию:", simple_operations)
print("Умножений при вычислении B @ x за все итерации:", simple_operations * iter_count)
print("Оценка не включает остальные арифметические операции.")
print("\nТеоретическая сложность метода Гаусса: O(n^3)")
print("Теоретическая сложность итерационных методов: O(k*n^2)")

# Исследование влияния округления коэффициентов
print("\nИсследование влияния округления коэффициентов:")
rounding_values = [4, 2, 1, 0]

for digits in rounding_values:
    # Округляем матрицу коэффициентов A, вектор правых частей оставляем прежним
    A_round = np.round(A, digits)
    b_round = b.copy()

    xmethod = gauss_method(A_round, b_round)
    delta_x = np.linalg.norm(xlib - xmethod)
    residual = residual_norm(A, xmethod, b)

    print(f"\nОкругление до {digits} знаков:")
    print("Решение:", xmethod)
    print("Отклонение от исходного решения:", delta_x)
    print("Число обусловленности округлённой матрицы:", np.linalg.cond(A_round))
    print("Невязка относительно исходной системы:", residual)

    x_seidel_round, iterations_round, converged_round = seidel_method(
        A_round, b_round, np.zeros(n), 1e-6
    )
    print("Количество итераций Зейделя:", iterations_round)
    print("Невязка решения Зейделя:", residual_norm(A_round, x_seidel_round, b_round))
    print("Точность Зейделя достигнута:", converged_round)

# Итоговое сравнение методов
print("\nИтоговое сравнение методов:")
methods = [
    ("NumPy", xlib, "-", "-"),
    ("Гаусс", x_gauss, "-", "-"),
    ("Простая итерация", x_iter, iter_count, iter_ok),
    ("Зейдель", x_seidel, seidel_count, seidel_ok),
]

for name, xmethod, iterations, converged in methods:
    print("\nМетод:", name)
    print("Решение:", xmethod)
    print("Норма невязки:", residual_norm(A, xmethod, b))
    print("Отклонение от NumPy:", diff_from_lib(xmethod, xlib))
    print("Относительная ошибка:", rel_diff(xmethod, xlib))
    print("Количество итераций:", iterations)
    print("Критерий остановки выполнен:", converged)
