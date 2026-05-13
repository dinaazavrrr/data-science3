import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ortools.linear_solver import pywraplp

# =====================================================================
# 1. БАГАТОКРИТЕРІАЛЬНА ОПТИМІЗАЦІЯ (MCDA)
# Оцінювання ефективності служб кур'єрської доставки в м. Володимир
# =====================================================================
def mcda_delivery_evaluation():
    print("=== ЕТАП 1: Багатокритеріальне оцінювання служб доставки (м. Володимир) ===")
    
    alternatives = ["Нова Пошта", "Укрпошта", "Meest Express"]
    
    # Критерії: Вартість(min), Швидкість(min), Відділення(max), Надійність(max)
    data = np.array([
        [70, 1, 4, 9],   # Нова Пошта
        [40, 4, 3, 6],   # Укрпошта
        [50, 3, 1, 7]    # Meest
    ], dtype=float)
    
    weights = np.array([0.4, 0.3, 0.1, 0.2])
    criteria_types = [False, False, True, True]
    
    normalized_data = np.zeros_like(data)
    for j in range(data.shape[1]):
        if criteria_types[j]: 
            normalized_data[:, j] = data[:, j] / np.max(data[:, j])
        else:                 
            normalized_data[:, j] = np.min(data[:, j]) / data[:, j]
            
    scores = np.dot(normalized_data, weights)
    
    df_results = pd.DataFrame({
        "Служба доставки": alternatives,
        "Оцінка (MCDA)": scores
    }).sort_values(by="Оцінка (MCDA)", ascending=False)
    
    print(df_results.to_string(index=False))
    print(f"\nРекомендація системи: Найкращою альтернативою є {df_results.iloc[0]['Служба доставки']}\n")

    # --- ВІЗУАЛІЗАЦІЯ 1 ---
    plt.figure(figsize=(8, 5))
    colors = ['#E53935', '#FBC02D', '#1E88E5'] # Кольори під бренди
    plt.bar(df_results["Служба доставки"], df_results["Оцінка (MCDA)"], color=colors)
    plt.title("Багатокритеріальне оцінювання служб доставки (MCDA)")
    plt.ylabel("Глобальна оцінка (від 0 до 1)")
    plt.ylim(0, 1)
    
    # Додаємо цифри над стовпчиками
    for i, v in enumerate(df_results["Оцінка (MCDA)"]):
        plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')
        
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

# =====================================================================
# 2. ЛІНІЙНЕ ПРОГРАМУВАННЯ (Google OR-Tools)
# Оптимізація раціону для собаки (мальтійська болонка, 9 років, 5 кг)
# =====================================================================
def lp_dog_diet_optimization():
    print("=== ЕТАП 2: Лінійне програмування (OR-Tools) ===")
    
    solver = pywraplp.Solver.CreateSolver('GLOP')
    if not solver:
        return
    
    x1 = solver.NumVar(0, solver.infinity(), 'Dry_Food')
    x2 = solver.NumVar(0, solver.infinity(), 'Wet_Food')
    
    solver.Minimize(0.4 * x1 + 0.6 * x2)
    
    solver.Add(0.25 * x1 + 0.10 * x2 >= 25.0)  # Білок
    solver.Add(0.15 * x1 + 0.05 * x2 <= 15.0)  # Жири
    solver.Add(3.5 * x1 + 1.0 * x2 >= 350.0)   # Калорії
    
    status = solver.Solve()
    
    if status == pywraplp.Solver.OPTIMAL:
        val_dry = x1.solution_value()
        val_wet = x2.solution_value()
        cost = solver.Objective().Value()
        
        print('Рішення знайдено!')
        print(f'Сухий корм: {val_dry:.1f} г')
        print(f'Вологий корм: {val_wet:.1f} г')
        print(f'Мінімальна вартість раціону на день: {cost:.2f} грн')

        # --- ВІЗУАЛІЗАЦІЯ 2 ---
        foods = ['Сухий корм', 'Вологий корм']
        amounts = [val_dry, val_wet]
        
        plt.figure(figsize=(6, 5))
        plt.bar(foods, amounts, color=['#8D6E63', '#FFA726'])
        plt.title(f"Оптимальний раціон (Вартість: {cost:.2f} грн/день)")
        plt.ylabel("Кількість (грами)")
        plt.ylim(0, max(amounts) + 20)
        
        for i, v in enumerate(amounts):
            plt.text(i, v + 2, f"{v:.1f} г", ha='center', fontweight='bold', fontsize=12)
            
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.show()
    else:
        print('Оптимального рішення не знайдено.')

if __name__ == '__main__':
    mcda_delivery_evaluation()
    lp_dog_diet_optimization()