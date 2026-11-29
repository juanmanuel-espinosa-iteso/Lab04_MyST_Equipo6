# Preguntas probables de las partes de JME, con respuesta corta y dónde está en el código

Para el ensayo del domingo y las preguntas de la exposición. Las preguntas son las de cada guía
(`docs/instrucciones/0X_*.md`, sección "Preguntas probables"); GC tiene las de las partes 02, 04, 05 y 07 (ablación y PPO).

## Parte 01 · Datos

**¿Por qué cada feature es causal?** Toda feature de la fila t usa solo barras con marca ≤ t: ventanas móviles hacia
atrás, EWM con `adjust=True` y cierre arrastrado hacia adelante, nunca back-fill (`data.compute_features`). La prueba
2 lo verifica recalculando con los datos hasta i (`tests/test_causality.py`).

**¿Dónde se ajusta el normalizador y por qué uno por fold?** En `data.build_fold_dataset` → `Normalizer.fit` con el
train de cada fold, y se congela para validación y prueba. Uno por fold porque el train crece: un normalizador global
usaría medias y desviaciones de años que el agente todavía no vio en ese fold.

**¿Qué hicieron con los huecos?** No se rellenan: el agente nunca decide en una barra inventada. `gap_hours` dice
cuántas horas faltan; la volatilidad usa r²/Δh sobre barras observadas para que los huecos no la sesguen; el gestor de
posiciones llena a la apertura posterior si el precio cruzó una barrera durante el hueco (`env._gap_exit`).

**¿Y las 30 filas de diferencia con el enunciado?** El archivo trae 75,588 filas y el enunciado dice 75,558. Ningún
conteo natural da 75,558: hay 75,082 barras únicas porque 506 filas de febrero–marzo de 2025 repiten una barra con el
Unix en microsegundos. Se usan las barras únicas y la explicación queda en `data_report.json` (`row_count_note`).

## Parte 03 · Entorno

**¿A qué precio llena su simulador?** A la apertura de la barra siguiente a la decisión (nunca al cierre de t), sin
slippage. Las salidas: al nivel exacto del stop o del take-profit si se tocan dentro de la barra, a la apertura si la
barra abre más allá del nivel, o al cierre por horizonte (`env.resolve_exit`). Costo de 0.125 % sobre la entrada y la
salida.

**¿Qué pasa si stop y take-profit caen en la misma barra?** Gana el stop (`intrabar="stop_first"`, conservador) y la
operación se marca `intrabar_ambiguous`. En la prueba, 0 de las 379 operaciones del agente fueron ambiguas, así que
cambiar a take-profit primero no mueve el resultado (parte 07).

**¿Por qué es semi-Markov y dónde se guarda la duración?** Cada decisión dura lo que dura la operación (de 1 a 24 h o
más con huecos), no un paso fijo. `step` devuelve τ en horas de reloj en `info["duration"]`, el
`SemiMarkovReplayBuffer` la guarda y devuelve γ^τ como descuento.

**¿Qué pierden con su definición de episodio?** Al entrenar, episodios de 720 barras con inicio aleatorio: el valor
después de 30 días solo entra por bootstrap y la cuenta se reinicia en cada episodio. A cambio, el agente ve muchos
regímenes distintos y la ruina (50 % del capital) es un estado terminal real.

## Parte 06 · Evaluación

**¿El agente le gana a comprar y mantener después de costos?** No. Pierde en los 4 folds (−15.2 % ± 9.5 % de media) y
no supera ni a BTC ni al S&P 500; solo al aleatorio y a siempre largo. En los folds 2–4 gana en bruto y pierde por
costos (reporte §6).

**¿Qué explica el fold más débil?** El 2 (2024, −25.4 %): la validación ya lo advertía (ningún candidato positivo),
operó 142 veces con 62 % de cortos en un año en que BTC subió 121 %, y en 7 meses laterales los costos fueron el
55 % de la pérdida.

**¿Cuál fue la peor operación y por qué la tomó?** Un corto del 5 de agosto de 2024 que salió por stop con −7.3 %,
después del desplome de ese día. Con la volatilidad disparada, el stop a σ̂·√24 queda lejos y la pérdida en el stop es
grande; el estado no distingue un choque que sigue de uno que revierte (reporte §7.1).

**¿Su agente es un largo disfrazado?** No: la correlación diaria con BTC va de −0.49 a +0.23 y la beta no pasa de 0.07
en valor absoluto salvo en 2025, cuando se comporta como corto filtrado (`return_correlation`).

## Parte 07 · Sensibilidad y producción

**¿Cuánto cambia el resultado si el take-profit se ejecuta primero? ¿Y con una barra de retraso?** Con take-profit
primero, nada (no hay operaciones ambiguas). Con una barra de retraso, −5.7 ± 6.8 pp en promedio, con solo 6–14 % de
las operaciones repetidas: es otra trayectoria (`same_trades_share`).

**¿Sobreviviría la ventaja con 50 fondos haciendo lo mismo?** No hay ventaja neta que repartir. Además, 50 fondos con
10 millones cada uno serían 8–11 veces el volumen de una hora típica, con un impacto del orden de 1.3–1.6 % por lado,
más de diez veces el costo supuesto.

## Parte 08 · Powell

**¿Cuál es su estado físico, de información y de creencia? ¿Dónde está la incertidumbre de la creencia?** Físico: el
capital y su máximo (la posición vive dentro de la transición porque solo se decide plano). Información: 18 features
de mercado. Creencia: deriva μ̂, **su error estándar** σ̂/√n_eff, el cociente t y la volatilidad EWMA; la
incertidumbre está en `belief_drift_se` y `belief_drift_t` (`data._belief_features`).

**¿Qué clase de política de Powell es su agente?** Un híbrido: VFA para entrar (argmax de la red Q de DQN) y PFA para
salir (el gestor con barreras y horizonte fijos, `env.barrier_levels`). Ver walkthrough §10.
