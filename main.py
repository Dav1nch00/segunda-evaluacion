# -*- coding: utf-8 -*-
"""
Solución ACO para TSP usando la lógica original de examen2
pero trabajando con instancias de tsplib95
"""

import numpy as np
import matplotlib.pyplot as plt
import tsplib95
import time

# ============================================
# 1. FUNCIONES DE UTILIDAD
# ============================================

def get_distance_matrix(cities):
    """
    Calcula la matriz de distancias euclidianas entre ciudades.
    Utiliza operaciones vectorizadas de numpy.
    """
    diff = cities[:, np.newaxis, :] - cities[np.newaxis, :, :]
    return np.sqrt(np.sum(diff**2, axis=-1))



def graficar_ruta(path, cities):
    """
    Grafica la ruta encontrada con flechas indicando la dirección.
    Incorpora los nodos numerados.
    """
    plt.figure(figsize=(10, 10))
    
    # Dibujar las flechas de la ruta
    for i in range(len(path)-1):
        start = cities[path[i]]
        end = cities[path[i+1]]
        plt.arrow(start[0], start[1],
                  end[0] - start[0], end[1] - start[1],
                  head_width=0.3,
                  head_length=0.3,
                  length_includes_head=True,
                  color='blue',
                  alpha=0.7)
    
    # Dibujar los nodos
    plt.scatter(cities[:, 0], cities[:, 1], color='red', s=100, zorder=5)
    
    # Etiquetar los nodos
    for i in range(len(cities)):
        plt.text(cities[i, 0], cities[i, 1], str(i), 
                fontsize=10, ha='center', va='center', color='white', weight='bold')
    
    path_length = sum(np.linalg.norm(cities[path[i]] - cities[path[i+1]]) 
                      for i in range(len(path)-1))
    path_length += np.linalg.norm(cities[path[-1]] - cities[path[0]])
    
    plt.title(f'Ruta: {path}\nLongitud: {path_length:.2f}', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.show()

# ============================================
# 2. ALGORITMO ACO CON LÓGICA DE EXAMEN2
# ============================================

def solve_tsp_aco(cities, n_ants=1000, alpha=1, beta=1, rho=0.5, delta=0.5, maxIter=100, seed=0):
    """
    Resuelve TSP usando Ant Colony Optimization.
    Implementa la lógica original de examen2 pero con matrices numpy.
    
    Parámetros:
    -----------
    cities : ndarray
        Matriz de ciudades [n_cities, 2]
    n_ants : int
        Número de hormigas
    alpha : float
        Factor de importancia de feromona
    beta : float
        Factor de importancia de heurística
    rho : float
        Tasa de evaporación de feromona
    delta : float
        Cantidad de feromona agregada
    maxIter : int
        Número máximo de iteraciones
    seed : int
        Semilla para reproducibilidad
    
    Retorna:
    --------
    best_path : list
        Mejor ruta encontrada
    best_path_length : float
        Longitud de la mejor ruta
    """
    
    np.random.seed(seed)
    
    n = len(cities)
    
    # Calcular matriz de distancias
    D = get_distance_matrix(cities)
    
    # Inicializar matriz de feromonas
    tho = np.ones([n, n])
    
    # Heurística: inverso de la distancia
    # Evitar división por cero en la diagonal
    nij = np.zeros([n, n])
    for i in range(n):
        for j in range(n):
            if i != j:
                nij[i, j] = 1 / D[i, j]
    
    best_path_length = np.inf
    best_path = None
    
    # Iteraciones principales
    for iter in range(maxIter):
        paths = []
        path_lengths = []
        
        # Construir soluciones para cada hormiga
        for ant in range(n_ants):
            current_city = np.random.randint(n)
            S = np.zeros(n, dtype=bool)  # Array de ciudades visitadas
            S[current_city] = True
            
            path = [current_city]
            path_length = 0
            
            # Construir ruta completa
            while False in S:
                unvisited = np.where(S == False)[0]
                
                # Calcular probabilidad de visitar siguiente ciudad
                pij = tho[current_city, unvisited]**alpha * nij[current_city, unvisited]**beta
                pij /= np.sum(pij)
                
                # Seleccionar siguiente ciudad según probabilidades
                next_city = np.random.choice(unvisited, p=pij)
                S[next_city] = True
                
                path.append(int(next_city))
                path_length += D[current_city, next_city]
                current_city = next_city
            
            # Cerrar el ciclo
            path_length += D[current_city, path[0]]
            path.append(path[0])
            
            paths.append(path)
            path_lengths.append(path_length)
        
        # Encontrar mejor ruta de esta iteración
        idx_pi_plus = np.argmin(path_lengths)
        pi_plus_path = paths[idx_pi_plus]
        pi_plus_length = path_lengths[idx_pi_plus]
        
        # Actualizar incumbente
        if pi_plus_length < best_path_length:
            best_path_length = pi_plus_length
            best_path = pi_plus_path.copy()
        
        # Evaporación de feromonas
        tho *= (1 - rho)
        
        # Refuerzo de feromonas: mejor de la iteración (pi+)
        for i in range(len(pi_plus_path) - 1):
            tho[pi_plus_path[i], pi_plus_path[i+1]] += delta / 2
        
        # Refuerzo de feromonas: mejor global
        for i in range(len(best_path) - 1):
            tho[best_path[i], best_path[i+1]] += delta / 2
        
        if (iter + 1) % 20 == 0:
            print(f"Iteración {iter + 1}/{maxIter} - Mejor distancia: {best_path_length:.4f}")
    
    return best_path, best_path_length

# ============================================
# 3. MAIN - Trabajar con instancia tsplib95
# ============================================

if __name__ == "__main__":
    
    # Archivos de la instancia (ajusta las rutas según tu sistema)
    tsp_file = "tsp/ulysses16.tsp"
    opt_file = "optimos/ulysses16.opt.tour"
    
    print("=" * 60)
    print("ACO para TSP - Lógica de examen2 con tsplib95")
    print("=" * 60)
    
    # Cargar problema
    print(f"\nCargando instancia: {tsp_file}")
    problem = tsplib95.load(tsp_file)
    
    # Extraer coordenadas y convertir a numpy array
    nodes = sorted(problem.get_nodes())
    coords_dict = problem.node_coords
    
    # Crear matriz de ciudades en orden de nodos
    cities = np.array([coords_dict[node] for node in nodes], dtype=float)
    n_cities = len(cities)
    
    print(f"Número de ciudades: {n_cities}")
    
    # Cargar tour óptimo si existe
    try:
        opt_tour = tsplib95.load(opt_file)
        optimal_path = [node for sublist in opt_tour.tours for node in sublist]
        
        # Convertir a índices (0-indexed)
        node_to_idx = {node: idx for idx, node in enumerate(nodes)}
        optimal_path_idx = [node_to_idx[node] for node in optimal_path]
        
        # Calcular longitud óptima
        optimal_length = sum(np.linalg.norm(cities[optimal_path_idx[i]] - cities[optimal_path_idx[i+1]]) 
                            for i in range(len(optimal_path_idx)-1))
        optimal_length += np.linalg.norm(cities[optimal_path_idx[-1]] - cities[optimal_path_idx[0]])
        
        print(f"Ruta óptima conocida: {optimal_path}")
        print(f"Longitud óptima: {optimal_length:.4f}")
        has_optimal = True
    except FileNotFoundError:
        print("No se encontró archivo de tour óptimo")
        has_optimal = False
    
    # Ejecutar ACO
    print("\n" + "=" * 60)
    print("Ejecutando ACO...")
    print("=" * 60)
    
    start_time = time.time()
    
    best_path, best_length = solve_tsp_aco(
        cities,
        n_ants=20,
        alpha=1,
        beta=1,
        rho=0.5,
        delta=0.5,
        maxIter=100,
        seed=0
    )
    
    end_time = time.time()
    execution_time = end_time - start_time
    
    # Resultados
    print("\n" + "=" * 60)
    print("RESULTADOS")
    print("=" * 60)
    print(f"Mejor ruta encontrada: {best_path}")
    print(f"Longitud encontrada: {best_length:.4f}")
    print(f"Tiempo de ejecución: {execution_time:.2f} segundos")
    
    if has_optimal:
        gap = ((best_length - optimal_length) / optimal_length) * 100
        print(f"GAP (%): {gap:.2f}")
    
    # Graficar la ruta
    print("\nGenerando gráfico...")
    graficar_ruta(best_path, cities)