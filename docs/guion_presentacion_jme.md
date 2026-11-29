# Guion de las diapositivas de JME (presentación del 30 de noviembre)

Contenido para que GC lo pase a `docs/presentacion.pdf` con su estructura. Son **6 de las 14** diapositivas, ≈ 5 min.
Cada una dice el mensaje (título), la figura o tabla que lo sostiene y lo que se dice en voz alta. Todas las cifras
salen de `artifacts/` y están en el reporte (sección entre paréntesis).

---

### 1. Cómo decide y cierra el agente (≈ 50 s) · reporte §3, walkthrough §5

**Título:** "El agente solo decide estando plano; el gestor de posiciones cierra"

**Visual:** esquema de una época de decisión: cierre de t → entra a la apertura de t + 1 → stop / take-profit a
σ̂·√24 o 24 h → siguiente época. (Si GC usa el GIF aquí, esta diapositiva se funde con la suya.)

**Decir:**
- 3 acciones: esperar, largo o corto. No hay acción de cerrar: lo hace el gestor (horizonte de 24 h y barreras a 1 σ̂·√H).
- Cada decisión dura lo que dura la operación; τ en horas de reloj entra al descuento γ^τ (semi-Markov).
- Costo de 0.125 % por lado sobre la entrada y la salida, todo el capital, sin apalancamiento.

---

### 2. Resultado en prueba (≈ 60 s) · reporte §6

**Título:** "El agente pierde en los 4 folds y no supera a ningún benchmark después de costos"

**Visual:** las 4 curvas de capital (`equity_curves_test_fold_{1..4}.png`) en cuadrícula 2 × 2.

**Decir:**
- Rendimiento total: −14.0 %, −25.4 %, −18.7 % y −2.8 % (media −15.2 % ± 9.5 %); Sharpe medio −0.83.
- BTC comprar y mantener: +155 % y +121 % en 2023–2024, −6.6 % y −10.7 % en 2025–2026. S&P 500: Sharpe 1.34.
- Le gana al aleatorio (−63 %) y a siempre largo (−52 %), pero no a no operar.

---

### 3. Por qué pierde: costos, no dirección (≈ 50 s) · reporte §6, pregunta 4

**Título:** "En los folds 2–4 el agente gana en bruto y pierde por costos"

**Visual:** tabla bruto / costos / neto por fold.

| Fold | Bruto | Costos | Neto |
|---|---|---|---|
| 1 | −0.063 | 0.077 | −0.140 |
| 2 | +0.071 | 0.326 | −0.254 |
| 3 | +0.240 | 0.427 | −0.187 |
| 4 | +0.017 | 0.045 | −0.028 |

**Decir:**
- La pérdida crece con el número de operaciones: 33 y 18 en los folds 1 y 4; 142 y 186 en los folds 2 y 3.
- El fold 2 (2024) es el más débil y la validación ya lo advertía: ninguno de los 96 candidatos tenía mediana positiva.

---

### 4. Qué sale mal en las peores operaciones (≈ 50 s) · reporte §7

**Título:** "Las peores pérdidas son stops justo después de choques extremos"

**Visual:** `max_drawdown_fold_2.png` (precio y operaciones del 5 de marzo al 16 de octubre de 2024).

**Decir:**
- Peores 3: corto del 5-ago-2024 (−7.3 %), corto del 7-mar-2025 (−6.1 %) y largo del 14-mar-2023 (−6.0 %). Las tres
  salen por stop, y como el stop está a σ̂·√24, la pérdida crece con la volatilidad del momento.
- Mayor drawdown: fold 2, −37.6 % horario en 7 meses laterales; los costos son el 55 % de la pérdida.
- Correlación con BTC de −0.49 a +0.23: no es un largo de BTC disfrazado; en 2025 actúa como corto filtrado.

---

### 5. Qué tan frágil es el resultado (≈ 50 s) · reporte §8, pregunta 6

**Título:** "Los supuestos del simulador mueven el resultado tanto como la estrategia"

**Visual:** tabla de Δ rendimiento total (media ± desviación de 4 folds, agente).

| Escenario | Δ rendimiento total |
|---|---|
| Take-profit primero | 0 (ninguna de 379 operaciones es ambigua) |
| Datos con 1 barra de retraso | −5.7 ± 6.8 pp |
| Latencia de 2 s (≈ 1.5 pb por lado) | +6.5 ± 13.4 pp |
| +5 / +10 / +25 pb por lado | −4.9 / −11.6 / −26.3 pp |

**Decir:**
- Con 1.5 pb de latencia el fold 2 cambia +26.6 pp: solo el 78 % de las operaciones se repite, el resto es otra
  trayectoria, porque la cuenta en el estado cambia las decisiones. Es fragilidad, no ventaja.
- Con +10 pb de slippage, cualquier ganancia bruta desaparece.

---

### 6. ¿Ventaja o artefacto? (≈ 40 s) · reporte §10–11

**Título:** "No hay ventaja que llevar a producción"

**Decir:**
- El simulador regala ejecución instantánea a la apertura, sin impacto ni préstamo de los cortos (≈ −0.9 y −1.8 pp en
  los folds 2 y 3 con un 5 % anual ilustrativo); todo eso empeora el resultado.
- Capacidad: 50 fondos con 10 millones cada uno serían 8–11 veces el volumen de una hora típica de BTCUSDT (46 a 65
  millones de USDT); el impacto sería del orden de 1.3–1.6 % por lado. Y la ventaja neta ya es negativa: no hay nada
  que repartir.
- Lo que sí funciona es el proceso: walk-forward con prueba tocada una vez, pruebas a mano y una pérdida explicada.

---

**Reparto sugerido:** GC abre (problema, EDA, contribución, entrenamiento, ablación y PPO, GIF) y JME sigue con estas 6;
el cierre lo dicen los dos. Ensayo cronometrado el domingo.
