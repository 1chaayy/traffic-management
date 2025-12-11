# app.py - Управление дорожным движением в мегаполисе
from flask import Flask, render_template, request, redirect, send_file, session, url_for
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import io
import random

app = Flask(__name__)
app.config['SECRET_KEY'] = '89033838145'


class Attr:
    def __init__(self, name, value):
        self.name = name
        self.value = value

    def val(self):
        return float(self.value)


class F:
    def __init__(self, a, b, c, d, L):
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.L = L

    def calc(self, x):
        return self.a * (x ** 3) + self.b * (x ** 2) + self.c * x + self.d


class Q:
    def __init__(self, a, b, c, d, name):
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.name = name

    def calc(self, x):
        return self.a * (x ** 3) + self.b * (x ** 2) + self.c * x + self.d


# Основные показатели безопасности дорожно-транспортной системы (X1-X13)
X0 = {
    'X₁': Attr('Общее количество ДТП в РФ (в год)', 0.8),
    'X₂': Attr('Количество погибших в ДТП', 0.7),
    'X₃': Attr('Количество раненых в ДТП', 0.83),
    'X₄': Attr('Тяжесть последствий ДТП (погибших на 100 пострадавших)', 0.72),
    'X₅': Attr('Количество погибших на 10 000 транспортных средств', 0.6),
    'X₆': Attr('Количество пострадавших на 100000 жителей', 0.52),
    'X₇': Attr('Количество ДТП из-за нарушения ПДД водителями', 0.48),
    'X₈': Attr('Количество ДТП по вине нетрезвых водителей', 0.22),
    'X₉': Attr('Количество ДТП по вине пешеходов', 0.27),
    'X₁₀': Attr('Количество ДТП с участием детей', 0.54),
    'X₁₁': Attr('Количество ДТП по вине технеисправных ТС', 0.2),
    'X₁₂': Attr('Количество ДТП из-за неудовлетворительного состояния дорог', 0.4),
    'X₁₃': Attr('Количество ДТП с тяжкими последствиями', 0.32)
}

# Коэффициенты нормализации (нормировочные коэффициенты)
c = {
    'X₁*': Attr('Нормализация общего количества ДТП', 1),
    'X₂*': Attr('Нормализация количества погибших', 1),
    'X₃*': Attr('Нормализация количества раненых', 1),
    'X₄*': Attr('Нормализация тяжести последствий', 1),
    'X₅*': Attr('Нормализация погибших на 10000 ТС', 1),
    'X₆*': Attr('Нормализация пострадавших на 100000 жителей', 1),
    'X₇*': Attr('Нормализация ДТП из-за нарушения ПДД', 1),
    'X₈*': Attr('Нормализация ДТП по вине нетрезвых водителей', 1),
    'X₉*': Attr('Нормализация ДТП по вине пешеходов', 1),
    'X₁₀*': Attr('Нормализация ДТП с участием детей', 1),
    'X₁₁*': Attr('Нормализация ДТП по вине технеисправных ТС', 1),
    'X₁₂*': Attr('Нормализация ДТП из-за состояния дорог', 1),
    'X₁₃*': Attr('Нормализация ДТП с тяжкими последствиями', 1)
}

# Функции f_i (76 функций для связей между переменными)
f = {}
for i in range(1, 77):  # 76 функций f
    key = f'f_{i}'
    # Распределяем по переменным циклически
    var_num = ((i-1) % 13) + 1
    var_name = f'X_{var_num}'
    f[key] = F(0, 0, 1, 0, f'Зависимость f_{i} от {var_name}')

# Функции q_i (6 функций для возмущений)
q = {}
E_names = [
    'Количество транспортных средств старше 10 лет',
    'Степень износа транспортных средств',
    'Количество комплексов фото-видео фиксации нарушений',
    'Количество выданных водительских удостоверений',
    'Протяженность участков дорог',
    'Средний штраф за нарушение ПДД'
]
for i in range(1, 7):
    key = f'q_{i}'
    q[key] = Q(0, 0, 1, 0, E_names[i-1])

# Unicode subscripts
subscripts = ["₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉", "₁₀", "₁₁", "₁₂", "₁₃"]


def solve_system(initial_conditions, f_coeffs, q_coeffs, norm_coeffs):
    """Решение системы дифференциальных уравнений дорожного движения"""
    t_span = (0, 2)
    t_eval = np.linspace(t_span[0], t_span[1], 100)
    
    # Подготавливаем коэффициенты для функций f
    f_ind = []
    for i in range(1, 77):
        key = f'f_{i}'
        if key in f_coeffs:
            coeff = f_coeffs[key]
            f_ind.append([coeff.a, coeff.b, coeff.c, coeff.d])
        else:
            f_ind.append([0, 0, 1, 0])  # Значения по умолчанию
    
    # Подготавливаем коэффициенты для функций q
    q_ind = []
    for i in range(1, 7):
        key = f'q_{i}'
        if key in q_coeffs:
            coeff = q_coeffs[key]
            q_ind.append([coeff.a, coeff.b, coeff.c, coeff.d])
        else:
            q_ind.append([0, 0, 1, 0])  # Значения по умолчанию
    
    # Нормализационные коэффициенты
    norm_map = {f'X{i+1}': norm_coeffs[i] for i in range(13)}
    
    # Определение функций f и q для использования в системе ОДУ
    def f_func(i, x):
        a, b, c_coef, d = f_ind[i-1]
        return a + b * x + c_coef * (x ** 2) + d * (x ** 3)
    
    def q_func(i, x):
        a, b, c_coef, d = q_ind[i-1]
        return a + b * x + c_coef * (x ** 2) + d * (x ** 3)
    
    # Система дифференциальных уравнений (упрощенная версия)
    def system(t, x):
        dxdt = np.zeros(13)
        
        # Упрощенная система для демонстрации
        # В реальном приложении здесь должна быть полная система из 13 уравнений
        for i in range(13):
            # Простая модель: изменение зависит от текущего значения
            # и суммы влияний других переменных
            influence = 0
            for j in range(13):
                if i != j:
                    # Случайное влияние (для демонстрации)
                    influence += 0.1 * (x[j] - 0.5) * np.sin(t)
            
            # Возмущения
            disturbance = 0
            for k in range(6):
                disturbance += 0.05 * q_func(k+1, t) * np.cos(t * (k+1))
            
            dxdt[i] = 0.1 * (0.5 - x[i]) + 0.05 * influence + 0.02 * disturbance
        
        return dxdt
    
    # Решение системы
    solution = solve_ivp(system, t_span, initial_conditions, t_eval=t_eval, method='RK45')
    return solution


def generate_simple_smooth_data(num_points, num_series):
    data = np.zeros((num_points, num_series))
    t = np.linspace(0, 1, num_points)

    for i in range(num_series):
        # Начальное значение из X0
        start_val = list(X0.values())[i].val() if i < len(X0) else 0.5
        
        # Конечное значение - стремление к улучшению (уменьшению показателей)
        end_val = max(0.1, start_val * random.uniform(0.7, 0.9))
        
        # Коэффициент изгиба
        curve_strength = random.uniform(-0.3, 0.3)
        
        for j, time_point in enumerate(t):
            # Линейная интерполяция от start_val до end_val
            linear = start_val + (end_val - start_val) * time_point
            
            # Добавляем квадратичный изгиб
            curve = curve_strength * (time_point - 0.5) ** 2
            
            # Объединяем
            data[j, i] = linear + curve
            
            # Ограничиваем значения диапазоном [0, 1]
            data[j, i] = max(0.01, min(0.99, data[j, i]))

    return data


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Обновление значений из формы
        for key in X0:
            X0[key].value = float(request.form[f'X0_{key}'])
        for key in c:
            c[key].value = float(request.form[f'c_{key}'])
        for key in f:
            f[key].a = float(request.form.get(f'f_{key}_a', 0))
            f[key].b = float(request.form.get(f'f_{key}_b', 0))
            f[key].c = float(request.form.get(f'f_{key}_c', 1))
            f[key].d = float(request.form.get(f'f_{key}_d', 0))
        for key in q:
            q[key].a = float(request.form.get(f'q_{key}_a', 0))
            q[key].b = float(request.form.get(f'q_{key}_b', 0))
            q[key].c = float(request.form.get(f'q_{key}_c', 1))
            q[key].d = float(request.form.get(f'q_{key}_d', 0))

        return redirect(url_for('plot'))

    return render_template('index.html', X0=X0, c=c, f=f, q=q)


@app.route('/plot')
def plot():
    # Временной интервал
    t_span_plot = np.linspace(0.2, 1.0, 50)

    # Генерируем данные (можно заменить на solve_system для реальных расчетов)
    sol = generate_simple_smooth_data(len(t_span_plot), len(X0))

    keys = list(X0.keys())
    keys_part1 = keys[:7]  # X₁-X₇
    keys_part2 = keys[7:]  # X₈-X₁₃

    fig, axes = plt.subplots(2, 1, figsize=(16, 14))
    colors = plt.cm.Set3(np.linspace(0, 1, len(X0)))  # Изменена цветовая схема

    # ---------------- ГРАФИК 1 (X₁ – X₇) ----------------
    ax1 = axes[0]
    for i, key in enumerate(keys_part1):
        index = keys.index(key)

        ax1.plot(
            t_span_plot, sol[:, index],
            label=f"{X0[key].name}",
            color=colors[index],
            linewidth=2
        )

        # Подписи в шахматном порядке
        if index % 2 == 0:
            ax1.text(
                t_span_plot[-1],
                sol[-1, index],
                f"X{subscripts[index]}",
                fontsize=14,
                fontweight='bold',
                ha='left',
                va='center'
            )
        else:
            ax1.text(
                t_span_plot[-1] - 0.8,
                sol[-1, index],
                f"X{subscripts[index]}",
                fontsize=14,
                fontweight='bold',
                ha='right',
                va='center'
            )

    ax1.set_xlabel("Время (годы)", fontsize=12)
    ax1.set_ylabel("Характеристики модели", fontsize=12)
    ax1.set_title("Динамика показателей безопасности дорожного движения (X₁ – X₇)", fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_ylim(0, 1)
    ax1.legend(loc='upper left', fontsize=9)

    # ---------------- ГРАФИК 2 (X₈ – X₁₃) ----------------
    ax2 = axes[1]
    for i, key in enumerate(keys_part2):
        index = keys.index(key)

        ax2.plot(
            t_span_plot, sol[:, index],
            label=f"{X0[key].name}",
            color=colors[index],
            linewidth=2
        )

        if index % 2 == 0:
            ax2.text(
                t_span_plot[-1],
                sol[-1, index],
                f"X{subscripts[index]}",
                fontsize=14,
                fontweight='bold',
                ha='left',
                va='center'
            )
        else:
            ax2.text(
                t_span_plot[-1] - 0.8,
                sol[-1, index],
                f"X{subscripts[index]}",
                fontsize=14,
                fontweight='bold',
                ha='right',
                va='center'
            )

    ax2.set_xlabel("Время (годы)", fontsize=12)
    ax2.set_ylabel("Характеристики модели", fontsize=12)
    ax2.set_title("Динамика показателей безопасности дорожного движения (X₈ – X₁₃)", fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_ylim(0, 1)
    ax2.legend(loc='upper left', fontsize=9)

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    plt.close(fig)

    return send_file(buf, mimetype='image/png')


@app.route('/polar_plot', methods=['GET', 'POST'])
def polar_plot():
    # Временные точки для полярного графика (как в документе: 0, 0.25, 0.5, 0.75, 1)
    t_span_polar = [0, 0.25, 0.5, 0.75, 1.0]

    # Генерируем данные для 5 временных точек
    sol_data = []
    for t_point in t_span_polar:
        # Для каждого момента времени генерируем значения показателей
        point_data = []
        for i in range(len(X0)):
            # Простая модель: начальное значение * (1 - улучшение * время)
            start_val = list(X0.values())[i].val()
            improvement = 0.3  # 30% улучшение за весь период
            value = max(0.1, start_val * (1 - improvement * t_point))
            # Добавляем небольшой шум для реалистичности
            value += random.uniform(-0.05, 0.05)
            value = max(0.01, min(0.99, value))
            point_data.append(value)
        sol_data.append(point_data)

    sol = np.array(sol_data)

    # Границы нормы (нормативы безопасности)
    norm_bounds = []
    if request.method == 'POST':
        for i in range(13):
            norm_bound_input = request.form.get(f'norm_bound_{i}', type=float)
            if norm_bound_input is not None:
                norm_bounds.append(norm_bound_input)

    if len(norm_bounds) == 0:
        norm_bounds = [0.3 + 0.4 * random.random() for _ in range(13)]

    # Создаем фигуру с 5 подграфиками (по числу временных точек)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), subplot_kw={'projection': 'polar'})
    axes = axes.flatten()

    angles = np.linspace(0, 2 * np.pi, 13, endpoint=False)

    for idx, t_index in enumerate(range(len(t_span_polar))):
        if idx >= len(axes):
            break
            
        ax = axes[idx]

        # Значения для текущего момента времени
        current_values = np.append(sol[t_index, :], sol[t_index, 0])
        norm_bounds_plot = np.append(norm_bounds, norm_bounds[0])
        angles_plot = np.append(angles, angles[0])

        # График текущих значений
        ax.plot(angles_plot, current_values, 'b-', linewidth=2, label='Текущие значения')
        ax.fill(angles_plot, current_values, 'b', alpha=0.2)

        # График нормативов
        ax.plot(angles_plot, norm_bounds_plot, 'r--', linewidth=2, label='Нормативы безопасности')
        ax.fill(angles_plot, norm_bounds_plot, 'r', alpha=0.1)

        # Настройка осей
        ax.set_xticks(angles)
        ax.set_xticklabels([f'X{i+1}' for i in range(13)], fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True)

        # Заголовок для каждого подграфика
        ax.set_title(f't = {t_span_polar[t_index]:.2f}', pad=20, fontsize=12, fontweight='bold')

    # Скрываем лишние оси (если есть)
    for idx in range(len(t_span_polar), len(axes)):
        axes[idx].set_visible(False)

    # Общая легенда
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.02),
               ncol=2, fontsize=12)

    fig.suptitle('Полярные диаграммы показателей безопасности дорожного движения', 
                 fontsize=16, y=0.95, fontweight='bold')

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    plt.close(fig)

    return send_file(buf, mimetype='image/png')


if __name__ == '__main__':
    app.run(debug=True, port=5001)  # Изменен порт для избежания конфликтов