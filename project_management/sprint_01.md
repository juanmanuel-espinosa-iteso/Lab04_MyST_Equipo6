# Sprint 01 — 23 al 29 de noviembre de 2026

## Objetivo (2–3 oraciones)

Entregar el Lab04 completo en una semana: entorno semi-Markov validado, agente de SB3 entrenado por fold con varias
semillas, evaluación walk-forward contra benchmarks y análisis de sensibilidad. El último commit debe quedar antes
del domingo 29 a las 23:59, revisado desde un clon limpio.

## Tareas

| Tarea | Responsable | Estado |
|---|---|---|
| Repo público, colaboradores, estructura, `requirements.txt`, `.gitignore`, `main.py` y README iniciales | JME | hecho |
| Guías por parte (`docs/instrucciones/`), contrato de artefactos y bitácora de decisiones | JME | hecho |
| Notas de clase: Powell (del Lab03) y resumen de la S18 y la S19 | JME | hecho |
| División del trabajo 50/50 confirmada (`00_flujo_de_trabajo.md`) | JME | hecho (2026-11-24) |
| 01 Datos, features causales, folds y normalizador + prueba de causalidad | JME | hecho (PR #1, 2026-11-25) |
| 02 EDA, regímenes y análisis de features | GC | hecho (PR #3, 2026-11-27) |
| 03 Entorno semi-Markov + `check_env` + operación de referencia | JME | hecho (PR #2, 2026-11-26) |
| 04 Contribución + prueba de la recompensa | GC | hecho (PR #4, 2026-11-27) |
| 05 Entrenamiento: líneas base, semillas, búsqueda de HP | GC | hecho (PR #7 y ajustes de la revisión en el #9, 2026-11-27) |
| 06 Evaluación, benchmarks, bitácora + identidad contable | JME | hecho (PR #5, 2026-11-27; con el agente desde el #7) |
| 07 Sensibilidad (JME) | JME | hecho (PR #8, 2026-11-27) |
| 07 Ablación, segundo algoritmo (PPO) y simulación visual | GC | hecho (PR #10, 2026-11-27) |
| 08 Formulación de Powell | ambos | hecho (PR #6; §6 corregido por GC en el #11) |
| 10 Reporte | ambos | en revisión (PR #12, 18 páginas, abierto el 2026-11-27) |
| 10 Walkthrough | ambos | JME hecho (rama `feat/jme-walkthrough`, 2026-11-28); GC pendiente |
| 10 Presentación (≤ 14 diapositivas, con el GIF) | GC arma, ambos llenan | pendiente (2026-11-28) |
| README: uso de IA de ambos | ambos | JME hecho; GC pendiente |
| 99 Corrida desde clon limpio (`python main.py`, entorno nuevo) | JME | en curso (2026-11-28; `pytest` en verde) |
| Post-mortem | JME borrador, GC agrega | borrador (2026-11-28) |
| Ensayo cronometrado (10 min) | ambos | pendiente (2026-11-29) |

## Bloqueos y desviaciones

- **Resuelto:** GC es colaborador y commitea desde su cuenta (primer commit el 2026-11-25).
- **Abierto:** invitar al profesor como colaborador; falta su usuario de GitHub.
- **Desviación de calendario:** las partes 02, 04 y 05 de GC se cerraron el 27 y no el 24–25 como decía el charter,
  así que la evaluación con el agente (06) y la sensibilidad (07) se hicieron el mismo día 27. El colchón del 28 para
  reporte y walkthrough se consumió en la integración (PR #7 a #11).
- **Desviación de tiempo de corrida:** con la ablación y PPO, `python main.py` pasó de ≈ 43 a ≈ 86 min (Mac de 11
  núcleos). Se acordó no recortar puntos de control mientras la corrida completa quepa en menos de 90 min.
- **Revisión cruzada:** cada parte entró por PR con revisión del otro integrante; las revisiones encontraron errores
  reales (día 0 de la prueba y JSON con NaN en el #5; reuso sin firma del entorno en el #7; 18 contra 30 operaciones en
  el GIF en el #10).
