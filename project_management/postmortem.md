# Post-mortem — Lab04 Equipo 6 (sprint del 23 al 29 de noviembre de 2026)

> Borrador de JME (2026-11-28). GC agrega su parte en las secciones marcadas.

## 1. Hitos: qué llegó a tiempo y qué no

| Hito del charter | Objetivo | Real | Por qué |
|---|---|---|---|
| Repo, guías, notas y charter | 23-nov | 23-nov | — |
| 01 Datos y features | 24-nov | 25-nov (PR #1) | el CSV traía Unix mezclado (μs desde 2025) y 1,114 horas faltantes; se resolvió antes de construir features encima |
| 03 Entorno y operación de referencia | 24-nov | 26-nov (PR #2) | el caso del horizonte que vence dentro de un hueco de datos (look-ahead sutil) y la bitácora que SB3 borraba con el reset automático |
| 02 EDA y 04 Contribución | 24-nov | 27-nov (PR #3, #4) | *(GC)* |
| 05 Entrenamiento | 25–26-nov | 27-nov (PR #7, #9) | *(GC)* |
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

*(GC: cuellos de botella técnicos de EDA, contribución, entrenamiento, ablación y PPO.)*

**Organizacionales.**
- **Dependencias en serie.** La evaluación con agente, la sensibilidad y el reporte esperaron al entrenamiento. Se
  mitigó construyendo y probando la maquinaria de la 06 y la 07 con las líneas base antes de tener el agente: el 27
  bastó con conectar `run_training_stage → run_evaluation_stage → run_sensitivity_stage`.
- **PR apilados.** El #10 iba sobre el #9 y el #11 sobre la rama del reporte, así que el orden de fusión importó y hubo
  que cambiar la base del #10 a mano. Sin la CLI de GitHub en la Mac, todo se hizo desde la web.
- **Balance de commits.** Al cierre del 27, GC llevaba 54 commits y JME 38 (sin merges). La parte 05 genera muchos
  commits de artefactos; JME lo compensó el 28 con el walkthrough, las guías y la gestión, cada uno en su commit.

*(GC: su lectura de la coordinación.)*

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

*(GC: lo que cambiaría en entrenamiento y selección.)*

## 5. Lecciones

1. Construir y probar la maquinaria con líneas base antes de tener el agente dejó la integración del 27 en horas.
2. Las revisiones cruzadas pagaron: cada PR grande tuvo al menos un hallazgo real.
3. Un resultado negativo bien medido (pérdida explicada por costos, sensibilidad, ablación y PPO) vale más que un
   número positivo frágil.
