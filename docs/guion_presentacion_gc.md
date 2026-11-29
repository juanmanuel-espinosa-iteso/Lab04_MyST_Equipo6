# Guion de las diapositivas de GC y reparto de la presentación (30 de noviembre)

`docs/presentacion.html` → `docs/presentacion.pdf` con `python docs/presentacion_figuras.py && python docs/generar_pdf.py
presentacion`. Son 13 diapositivas más portada y cierre. Las de JME siguen `docs/guion_presentacion_jme.md`; su
diapositiva 1 (cómo decide el agente) se fundió con la simulación visual en la 4, como proponía su guion.

## Reparto y tiempo (≈ 10 min)

| # | Diapositiva | Quién | Tiempo |
|---|---|---|---|
| — | Portada | GC | 15 s |
| 1 | El problema y el protocolo | GC | 35 s |
| 2 | Regímenes (pregunta 1) | GC | 35 s |
| 3 | Estado de información (pregunta 2) | GC | 45 s |
| 4 | Cómo decide y cierra el agente + GIF en vivo | GC | 55 s |
| 5 | Contribución (pregunta 3) | GC | 40 s |
| 6 | Entrenamiento y selección | GC | 45 s |
| 7 | Resultado en prueba (preguntas 4 y 5) | JME | 60 s |
| 8 | Por qué pierde: costos | JME | 45 s |
| 9 | Peores operaciones y drawdown (§3.9) | JME | 45 s |
| 10 | Sensibilidad (pregunta 6) | JME | 50 s |
| 11 | Ablación (pregunta 7) | GC | 40 s |
| 12 | PPO contra DQN (pregunta 7) | GC | 30 s |
| 13 | Fallas de producción (§3.10) | JME | 35 s |
| — | Cierre: ¿ventaja o artefacto? | los dos | 25 s |

GC ≈ 5.7 min, JME ≈ 3.9 min y el cierre 25 s: 10 min justos, sin margen para las transiciones. Si el ensayo se
pasa, se recortan la 2 y la 12 (≈ 30 s).

**GIF en vivo (diapositiva 4):** exponer desde `docs/presentacion.html` abierto en el navegador (← → o espacio para
cambiar, F para pantalla completa). En la diapositiva 4 el GIF se anima solo: empieza al entrar y se reinicia con un
clic. Dura ≈ 21 s (169 cuadros a 8 por segundo). El PDF lleva un cuadro fijo; si el navegador falla, se expone el PDF
y se abre `artifacts/agent_simulation.gif` aparte.

---

### Portada (15 s)
- Somos el equipo 6. Entrenamos un agente de RL para operar BTCUSDT horario y lo evaluamos en walk-forward con costos.
- Adelanto la conclusión: no le gana a no operar, y vamos a mostrar por qué.

### 1. El problema y el protocolo (35 s)
- Cada hora, estando plano, el agente decide esperar, comprar o vender en corto, con todo el capital y 0.125 % por lado.
- 75,082 barras; las horas faltantes no se rellenan, para no decidir sobre barras inventadas.
- 4 folds con ventana expansiva: el modelo se elige en validación y la prueba se toca una sola vez.

### 2. Regímenes (35 s) · pregunta 1
- Con giros de 45 % salen 10 tramos en el train del fold 4 (8 en el del fold 1): de −83 % a +1,224 %.
- Las caídas tienen 87–92 % de volatilidad anual y las alzas de 2019 y 2020–21 de 64–71 %: la volatilidad cambia con
  el régimen.
- Los giros se conocen después de ocurrir, así que solo describen el train y no entran al estado.

### 3. Estado de información (45 s) · pregunta 2
- Comparamos cada variable con el rendimiento de las 24 h siguientes, en muestras sin traslape cada 25 h. Repetimos el
  análisis en los 25 desfases, para no depender de la muestra.
- Volatilidad y creencia (barras azules y verdes) informan el tamaño del movimiento en todos los desfases. La dirección
  (barras naranjas) sale significativa en pocos desfases: la mejor, `ret_24h`, en 5 a 11 de 25.
- Conservamos las 22 variables más la cuenta y rechazamos los precios crudos, porque el log-precio no es estacionario.
- Esto ya anticipa el resultado: una ventaja direccional chica frente a 0.25 % por vuelta.

### 4. Cómo decide y cierra (55 s) · con el GIF en vivo
- Decide al cierre de la hora y entra a la apertura siguiente. No hay acción de cerrar: el gestor sale por stop o
  take-profit a una σ̂·√24 de la entrada, o a las 24 h.
- La red aprende cuándo entrar; la salida es una regla fija. Cada decisión dura τ horas, y por eso descontamos con γ^τ
  (semi-Markov).
- **GIF:** las 2 semanas con más operaciones (fold 3, febrero–marzo de 2025). Triángulos = entradas, cruces = salidas
  con su color, líneas punteadas = stop y take-profit. Abajo, el capital contra BTC: −5.5 % contra −10.6 %.

### 5. Contribución (40 s) · pregunta 3
- Pagamos el log neto de cada operación al cerrarla, y esperar vale 0. La suma es exactamente ln del capital final:
  el agente optimiza lo mismo que evaluamos.
- Pagarla por barra diluye el crédito (la señal de siempre largo cae de −0.063 a −0.015) y castiga de inmediato el
  costo de entrada.
- Sin costos, siempre largo parecería ganar +0.53 cuando en realidad pierde 99 % del capital.

### 6. Entrenamiento y selección (45 s)
- DQN con un buffer que descuenta cada transición con γ^τ. Hay 16 configuraciones, 6 puntos de control y 3 semillas:
  96 candidatos por fold.
- El criterio se fijó antes de ver resultados: mediana entre semillas del crecimiento log en validación, y a prueba va la
  semilla mediana.
- Dos señales de alarma desde la validación: en los folds 2 y 4 ni el mejor candidato le gana a no operar, y las
  semillas difieren mucho (fold 3: de +0.04 a −1.00).
- *Paso a JME con los resultados en prueba.*

### 11. Ablación (40 s) · pregunta 7
- Reentrenamos la configuración elegida quitando una familia a la vez.
- En validación todas parecen aportar, pero está sesgado: la base es la mejor de 96 y las variantes no pasaron por esa
  selección. En prueba, ninguna familia de mercado aporta de forma consistente.
- La que más pesa es la cuenta: sin ella el agente opera más (177 contra 134), porque la caída del capital lo frena.

### 12. PPO (30 s) · pregunta 7
- PPO con la misma búsqueda y el mismo criterio queda peor (−0.49 contra −0.17) y opera más del doble.
- Su GAE no tiene el descuento semi-Markov, y lo declaramos. Pero lo importante es que ninguno de los dos le gana a no
  operar: el límite está en la señal, no en el algoritmo.
- *Paso a JME con producción.*

### Cierre (los dos)
- GC: no hay ventaja, y el resultado es frágil.
- JME: el límite es la señal; lo que sí se sostiene es el proceso. ¿Preguntas?
