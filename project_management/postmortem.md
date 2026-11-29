# Post-mortem — Lab04 Equipo 6 (sprint del 23 al 29 de noviembre de 2026)

> JME (2026-11-28) y GC (2026-11-29): cada quien escribió las filas y secciones de sus partes.

## 1. Hitos: qué llegó a tiempo y qué no

| Hito del charter | Objetivo | Real | Por qué |
|---|---|---|---|
| Repo, guías, notas y charter | 23-nov | 23-nov | — |
| 01 Datos y features | 24-nov | 25-nov (PR #1) | el CSV traía Unix mezclado (μs desde 2025) y 1,114 horas faltantes; se resolvió antes de construir features encima |
| 03 Entorno y operación de referencia | 24-nov | 26-nov (PR #2) | el caso del horizonte que vence dentro de un hueco de datos (look-ahead sutil) y la bitácora que SB3 borraba con el reset automático |
| 02 EDA y 04 Contribución | 24-nov | 27-nov (PR #3, #4) | la 02 se abrió el 25 y la revisión encontró que las conclusiones de dirección cambiaban con la fase de la malla de muestreo; se rehízo el 26 con la malla de reloj y los 25 desfases, ya con el objetivo del #2. La 04 usa el `TradeOutcome` del entorno, así que se escribió el 26, cuando se fusionó el #2. Las dos se fusionaron el 27 |
| 05 Entrenamiento | 25–26-nov | 27-nov (PR #7, #9) | esperó a la 03 y la 04. El piloto del fold 1 sobreajustaba (+22.6 en el train contra −0.20 en validación con 300k pasos), así que se agregaron los puntos de control como hiperparámetro antes de la búsqueda. La búsqueda tarda ≈ 41 min y la revisión del #7 pidió tres ajustes (#9) |
| 06 Evaluación | 26-nov | maquinaria 25-nov; con el agente 27-nov (PR #5) | dependía del modelo de la 05 |
| 07 Sensibilidad, ablación y PPO | 27-nov | 27-nov (PR #8, #10) | a tiempo, pero el mismo día que la 05 y la 06 |
| Reporte, walkthrough, presentación | 28-nov | reporte 27–28-nov (PR #11, #12); walkthrough y presentación 28-nov | el colchón del 28 se consumió en la integración |
| Clon limpio y último commit | 29-nov | corrida limpia el 28-nov (155 min, sin errores) | se adelantó un día para tener margen si fallaba |

**Lectura.** Las partes sin dependencias (01, 03 y la maquinaria de la 06) salieron entre el 24 y el 26. Todo lo que
dependía del agente entrenado se juntó el 27: ese día se fusionaron 9 PR (#3 a #11). La ruta
crítica fue 02 → 04 → 05 → 06 con agente → 07 → reporte.

## 2. Cuellos de botella

**Técnicos (JME).**
- **Datos.** El conteo de filas del enunciado (75,558) no coincide con el archivo (75,588); se documentó la causa (506
  barras repetidas en microsegundos) en lugar de forzar el número. Las ventanas de reloj dejaban features en NaN días
  enteros tras el hueco de 145 h; se cambiaron a ventanas por barras observadas con varianza por hora.
- **SB3 y el semi-Markov.** Hubo que leer el código de SB3 2.9 para ver que `DQN.train` ya multiplica por
  `replay_data.discounts`: bastó con devolver γ^τ en el buffer, sin reescribir el algoritmo. El `VecEnv` reiniciaba el
  entorno y borraba la bitácora; se guardó el episodio terminado.
- **Leer la sensibilidad.** Como la cuenta está en el estado, el agente cambia de decisiones cuando cambia su capital,
  y un +26.6 pp por 1.5 pb de latencia (fold 2) no se podía interpretar. Se agregó `same_trades_share` para separar el
  efecto directo de las decisiones nuevas.
- **Tiempo de cómputo.** El pipeline pasó de ≈ 43 a ≈ 86 min con la ablación y PPO. El reuso de modelos con firma
  (`LAB04_REUSE_MODELS=1`, ≈ 3.5 min) permitió iterar el reporte sin reentrenar. En una Mac de 8 núcleos la corrida completa
  tarda ≈ 155 min: el tiempo escala con los núcleos, así que para la entrega se anotaron los dos tiempos en el README.

**Técnicos (GC).**
- **EDA: una conclusión frágil a la muestra.** La primera versión muestreaba cada 25 filas válidas. Cuando el objetivo
  cambió en solo 113 filas (al alinearlo con el entorno en el #2), cambiaron las features con dirección significativa.
  Se fijó la malla en horas de reloj y se repitió el análisis en los 25 desfases. Con 200 permutaciones por desfase
  habría tardado ≈ 27 min, así que se usó un umbral de azar común con 8 por desfase. La conclusión de fondo (la
  volatilidad informa el tamaño y la dirección es frágil) quedó sustentada en los 25 desfases y no en una sola muestra.
- **Contribución sin reentrenar.** Comparar tres contribuciones entrenando un agente con cada una no cabía en el
  sprint. Se resolvió grabando los `TradeOutcome` de políticas fijas y aplicando las tres a las mismas operaciones
  (`collect_outcomes`). La pregunta 3 (terminal contra por paso) se respondió igual, con `per_bar_contributions`.
- **Sobreajuste y criterio de selección.** Con 300k pasos fijos, el agente memorizaba el train. Los pasos pasaron a ser
  un hiperparámetro elegido en validación (6 puntos de control por corrida). El criterio de la guía, la mediana del
  Sharpe, no está definido para un agente que no opera, así que antes de ver resultados se fijó el crecimiento log
  (criterio A). La dispersión entre semillas fue tan grande como la diferencia entre configuraciones (en el fold 3,
  +0.037, +0.005 y −0.998), y por eso va a prueba la semilla mediana y no la mejor.
- **Tiempo de la búsqueda.** `model.predict` en recorridos de un año completo era el cuello de botella. Se reemplazó por
  `as_policy`, que llama a la red Q directamente (prueba de que decide igual que `predict`), y el train se puntúa solo en
  el último punto de control. El reuso de la búsqueda (`LAB04_REUSE_MODELS`) primero se hizo sin firma del entorno ni de
  las features; la revisión del #7 lo atrapó y el #9 agregó a la firma los parámetros del entorno, las features y el
  hash de los datos.
- **Ablación que reproduzca al elegido.** Para que la diferencia se deba solo a la familia, la base tenía que ser el
  mismo modelo de la búsqueda. Eso exigió detener el entrenamiento en el punto elegido con el calendario de ε del
  total (`_Checkpoints`), y `run_ablation_stage` lo verifica en cada corrida. Aun así, el Δ de validación está sesgado
  (la base es el mejor de 96), y solo la prueba sirvió para leer la ablación.
- **PPO dentro del presupuesto.** A ≈ 3.5 min por corrida, la rejilla de 16 de DQN habría pasado el pipeline de 1.5 h.
  Se usó una rejilla de 8 con la red fija, y quedó declarado que su GAE descuenta por decisión y no con γ^τ.

**Organizacionales.**
- **Dependencias en serie.** La evaluación con agente, la sensibilidad y el reporte esperaron al entrenamiento. Se
  mitigó construyendo y probando la maquinaria de la 06 y la 07 con las líneas base antes de tener el agente: el 27
  bastó con conectar `run_training_stage → run_evaluation_stage → run_sensitivity_stage`.
- **PR apilados.** El #10 iba sobre el #9 y el #11 sobre la rama del reporte, así que el orden de fusión importó y hubo
  que cambiar la base del #10 a mano. Sin la CLI de GitHub en la Mac, todo se hizo desde la web.
- **Balance de commits.** Al cierre del 27, GC llevaba 54 commits y JME 38 (sin merges). La parte 05 genera muchos
  commits de artefactos; JME lo compensó el 28 con el walkthrough, las guías y la gestión, cada uno en su commit.

**La lectura de GC.**
- **Mis partes eran la ruta crítica.** 02, 04 y 05 iban en serie y la 05 dependía además de la 03, así que cada día de
  retraso en la 02 se pasó directo al entrenamiento. Haber hecho el piloto de un fold de la 05 el 25, con el entorno en
  revisión, habría encontrado el sobreajuste dos días antes.
- **El 27 abrí cuatro PR en pocas horas** (#7, #9, #10 y #11), tres de ellos apilados. JME tuvo que revisarlos en orden
  y la carga de revisión se juntó en una noche. Hubiera sido mejor abrir la 05 en dos PR (buffer y líneas base primero,
  búsqueda después) desde el 26.
- **Las revisiones cruzadas encontraron problemas reales en las dos direcciones.** La fase de la malla (#3) y el reuso
  sin firma del entorno (#7) los atrapó JME; el día 0 de la prueba y el JSON con NaN (#5) los atrapé yo. Revisar
  corriendo `pytest` y comparando las cifras contra los CSV, y no solo leyendo el diff, fue lo que los hizo visibles.

## 3. Riesgos del charter: cuáles se materializaron

| # | Riesgo | ¿Pasó? | Qué se hizo |
|---|---|---|---|
| 1 | El entrenamiento no cabe en `main.py` | parcial | ≈ 86 min; búsqueda en paralelo, política rápida (`as_policy`) y reuso con firma |
| 2 | Look-ahead | se evitó | entrada a la apertura de t + 1, horizonte dentro de un hueco y prueba de causalidad |
| 3 | Error del simulador | se atrapó en revisión | día 0 de la prueba y JSON con NaN (PR #5); reuso sin firma del entorno (PR #7) |
| 4 | El agente no supera a plano | **sí** | pierde en los 4 folds; se reporta con honestidad y se explica qué mide (pregunta 5) |
| 5 | Sobreajuste a validación | **sí** | mejor de 96 candidatos (+0.225 en validación del fold 1) contra −14 % en prueba; se declaró la maldición del ganador |
| 6 | Commits desbalanceados | **sí**, temporalmente | ver §2 |
| 7 | Versiones en otra máquina | se probó | clon limpio con entorno nuevo de Python 3.12 en otra Mac: 117 pruebas en verde y `main.py` sin errores en 155 min, con artefactos idénticos salvo los tiempos |

## 4. Qué cambiaría para producción

- **Ejecución.** Datos por debajo de la hora (al menos de 1 min) para resolver el orden de stop y take-profit dentro de
  la barra y medir latencia de verdad, en lugar de σ̂·√(2/3600); comisiones por nivel de volumen y órdenes límite.
- **Costos que el simulador regala.** Financiamiento de cortos (≈ 0.9 y 1.8 pp en los folds 2 y 3, según el tiempo en
  corto), slippage por tamaño y el costo de reentrenar.
- **Riesgo.** Límites duros fuera de la política (pérdida diaria, exposición, apagado automático), dimensionamiento por
  volatilidad en lugar de todo el capital, y la cuenta como freno explícito y no aprendido.
- **Operación.** Reentrenamiento con calendario fijo y validación previa, monitoreo de deriva de las features (la
  información mutua cambia entre folds) y registro de cada decisión con su estado, como la bitácora actual.
- **Proceso.** Integración continua con `pytest` en cada PR y una corrida corta del pipeline, para no depender de
  revisar a mano.

**Entrenamiento y selección (GC).**
- **Más de un año para elegir.** Con un solo año de validación y 96 candidatos, el elegido queda sesgado hacia arriba
  (en los folds 2 y 4 ni el mejor le ganó a no operar). Validaría en varias ventanas (walk-forward anidado dentro del
  train), o con una rejilla más chica fijada de antemano, para que la selección busque entre menos opciones.
- **Ensamble de semillas en lugar de una semilla.** La semilla pesa tanto como la configuración o la familia (en la
  base de la ablación, el fold 1 va de −0.15 a −0.42 en prueba según la semilla). Usaría más semillas (5 o más) y
  llevaría a prueba el ensamble (voto o promedio de Q̄), que es más estable que la semilla mediana.
- **Entrenar con costos más altos que los de evaluación.** El agente pierde por rotación, y +5 pb ya le quitan 4.9 pp.
  Entrenar con un margen de costo, o buscar también H y k en validación, lo empujaría a operar menos y solo cuando la
  señal bruta cubra la vuelta.
- **Episodios más largos o sin reiniciar la cuenta.** En entrenamiento la cuenta se reinicia cada 30 días y en
  evaluación recorre el año completo, así que en prueba el agente ve caídas de capital que nunca vio al entrenar. Esto
  importa porque la cuenta es la familia que más pesa en la ablación y un mecanismo plausible de la fragilidad del fold 2.
- **El segundo algoritmo con el mismo descuento.** Comparar DQN y PPO con γ^τ en ambos (un GAE semi-Markov) separaría
  el efecto del algoritmo del efecto del descuento.

## 5. Lecciones

1. Construir y probar la maquinaria con líneas base antes de tener el agente dejó la integración del 27 en horas.
2. Las revisiones cruzadas pagaron: cada PR grande tuvo al menos un hallazgo real.
3. Un resultado negativo bien medido (pérdida explicada por costos, sensibilidad, ablación y PPO) vale más que un
   número positivo frágil.
