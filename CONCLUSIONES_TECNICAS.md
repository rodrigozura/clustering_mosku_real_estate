# Conclusiones: perfiles físicos de publicaciones inmobiliarias

**Respuesta principal:** sí es posible construir perfiles físicos interpretables y describir sus precios publicados, su ubicación y los indicadores de acceso al metro registrados. Sin embargo, esos perfiles dependen de las variables, el método y sus parámetros: **no se ha probado que exista una única segmentación natural del mercado**. Las diferencias son descriptivas, no relaciones causales.

## Alcance y preparación

La unidad de análisis es **una publicación**; un identificador único de fila no confirma una propiedad, una transacción o una persona única. De 50.000 publicaciones originales se descartaron 247 por inconsistencias de superficie y, entre las restantes, 1.266 porque el año de construcción era posterior al de publicación. Cinco registros cumplían ambas condiciones, por lo que no deben descontarse dos veces. Quedaron 48.487 publicaciones. La limpieza y sus comprobaciones están en [01_limpieza_eda.ipynb](01_limpieza_eda.ipynb), celdas `eda-load` y `eda-join-clean`.

La representación usa superficie total en m², cantidad de habitaciones, antigüedad en años al publicar y piso relativo —piso dividido por pisos totales, sin unidad—. Cada variable se centra y divide por su desviación estándar poblacional (`ddof=0`). Precio, ubicación y minutos al metro se utilizan **después** del agrupamiento; no forman los grupos. Ver [02_objetivos_preparacion.ipynb](02_objetivos_preparacion.ipynb), celdas `prep-roles-text` y `prep-load-intro`, y [03_clustering_final.ipynb](03_clustering_final.ipynb), `final-preparation`.

El análisis actual compara K-means, DBSCAN y mezclas gaussianas (GMM) sobre esa misma representación. Se completaron 22 configuraciones de K-means, cinco de DBSCAN y 24 de GMM: 51 ajustes de configuraciones, sin contar inicializaciones internas. K-means y GMM incluyen K=1 como referencia y K=2 a 8; DBSCAN no requiere fijar K. Una sexta configuración de DBSCAN quedó bloqueada por el límite de recursos: sus 7.122.257 entradas de vecindad superaban el máximo de 5.000.000. Esto no es una evaluación negativa de su calidad. Fuentes: `final-kmeans-fit`, `final-dbscan-fit`, `final-gmm-fit` y `final-run-summary` de 03.

Los archivos fueron proporcionados localmente. No se verificaron el origen externo ni la licencia de los datos utilizados.

## Pregunta principal

> ¿Es posible identificar perfiles interpretables de publicaciones de propiedades a partir de sus características físicas y, si los hay, cómo se describen sus precios, ubicaciones y condiciones de accesibilidad?

Sí, como **resúmenes condicionados al procedimiento elegido**. Por ejemplo, K-means con K=2 distingue grupos con medianas de superficie de 58,9 y 84,8 m² y de dos y tres habitaciones; sus medianas de precio publicado son aproximadamente 9,8 y 14,8 millones de RUB. Pero su distancia mediana al centro es muy similar: 13,23 y 13,21 km. Una diferencia física y de precio no implica necesariamente una diferencia en ese resumen de ubicación ni explica su causa. Las medianas describen grupos, no los valores de cada aviso. Fuentes: `final-kmeans-cases` y `final-posthoc-results` de 03.

## Preguntas específicas

### 1. ¿Qué variables físicas tienen significado, calidad y variación suficientes para comparar las publicaciones sin duplicar información de manera injustificada?

Las cuatro variables elegidas tienen una interpretación física directa y, luego de las reglas de limpieza, permiten comparar los 48.487 registros conservados. Superficie y habitaciones, sin embargo, están muy relacionadas: su correlación es aproximadamente 0,889. Representan dimensiones distintas, pero incluir ambas da más peso a información relacionada. La estandarización iguala escalas; **no elimina esa redundancia**. La selección es defendible, no una demostración de independencia ni de que sea la única representación adecuada. Fuentes: 01, `eda-distributions-intro` y sus tablas exploratorias; 02, `prep-roles-text`.

### 2. ¿Se distinguen grupos físicamente coherentes e interpretables, o predominan diferencias graduales sin una separación clara?

Se obtienen grupos que pueden describirse, pero su cantidad y sus fronteras cambian con el método. El ejemplo K-means de dos grupos resume un contraste de superficie y habitaciones. En GMM con K=3 y semilla 11, los grupos tienen medianas de 50,2 m² y una habitación, 84,8 m² y tres habitaciones, y 64,9 m² y dos habitaciones; contienen 14.452, 14.738 y 19.297 avisos, respectivamente. Son ejemplos, no ganadores.

DBSCAN con `min_samples=8` y cuantil 0,95 produce ocho grupos y 991 puntos de ruido; hay grupos de solo 11 a 15 registros. El ruido es una categoría del método, no un dato inválido. Las vistas de dos variables pueden superponerse porque omiten otras dimensiones: no prueban por sí solas ni separación verdadera ni ausencia de estructura. En GMM, algunos autovalores mínimos de las matrices de covarianza se aproximan al valor de regularización; convergencia o alta probabilidad interna tampoco demuestran verdad ni calibración. Fuentes: 03, `final-dbscan-summary`, `final-dbscan-cases`, `final-gmm-summary`, `final-gmm-cases` y `final-conclusion`.

### 3. Si se obtienen grupos útiles, ¿cuántas publicaciones contienen y cuáles son sus características físicas en unidades comprensibles?

En el K-means K=2 anterior, los grupos 0 y 1 contienen 33.591 y 14.896 publicaciones; sus medianas son 58,9/84,8 m², 2/3 habitaciones y 35/35 años. En GMM K=3 los tres tamaños y medianas anteriores muestran otra descripción de la misma población. En DBSCAN, para la configuración mencionada, 47.496 registros quedan asignados a grupos y 991 como ruido. Los grupos pequeños requieren especial cautela: una mediana con pocos casos resume menos observaciones y no debe generalizarse sin más.

Las tablas de perfiles de 03 presentan N y cuartiles 25, mediana y 75 en unidades originales. Los perfiles y tablas posteriores usan la población completa de cada caso, no los denominadores de las muestras empleadas para algunas métricas o gráficos. Véanse `final-kmeans-cases`, `final-dbscan-cases`, `final-gmm-cases` y `final-posthoc-results`.

### 4. ¿Cómo se distribuyen el precio publicado, la ubicación y la accesibilidad dentro de cada perfil y entre perfiles?

Las tablas posteriores permiten comparar cuartiles dentro de cada grupo, composición por okrug y minutos de metro separados por modo registrado. La mediana global del precio publicado es 11.143.000 RUB. Es un precio total solicitado, no una transacción, medida de demanda ni valor real ajustado por inflación; se mezclan años de publicación.

En K-means K=2, además de las medianas de precio y distancia ya citadas, las proporciones registradas como `walk` son 20,41 % y 20,71 %, y las de SVAO son 13,41 % y 13,14 %. Estas semejanzas se refieren solo a esos resúmenes: no establecen distribuciones idénticas ni ausencia de efectos de ubicación. En GMM K=3, los dos primeros grupos citados tienen medianas de precio aproximadas de 8,4 y 14,7 millones de RUB. En DBSCAN, el ruido también se conserva en la caracterización posterior, junto con todos los grupos.

Hay 11 okrugs observados; el análisis no es exhaustivo por los 129 distritos ni representa necesariamente toda Moscú. Las 48.487 publicaciones tienen un valor numérico finito y positivo en el campo de minutos, entre 2 y 328: para `walk`, N=9.942 y Q25/mediana/Q75=7/12/20 minutos; para `transport`, N=38.545 y 30/51/82. Son categorías literales del registro, no subtipos de transporte ni rutas verificadas, y no miden toda la accesibilidad urbana. Los cuartiles no son límites individuales. Fuentes: 03, `final-posthoc-text` y `final-posthoc-results`.

### 5. ¿Cuánto cambian las conclusiones ante decisiones razonables de variables, preparación y evaluación, y qué evidencia sostendría una segmentación débil o inexistente?

En la ejecución actual cambian K, semillas y parámetros, no el conjunto de variables ni el procedimiento de preparación. Por ejemplo, en DBSCAN con `min_samples=8`, los cuantiles 0,85/0,90/0,95 producen 50/33/8 grupos y 3.966/2.408/991 puntos de ruido. Esa sensibilidad limita cualquier lectura única. En K-means, la inercia describe dispersión física dentro de grupos y disminuye al permitir más grupos; debe leerse junto con los perfiles y la reducción adicional conseguida, no como un codo automático ni un K ganador. La curva muestra media y rango entre semillas, mientras que los perfiles corresponden al representante seleccionado. Inercia y BIC son criterios propios de métodos diferentes, no una clasificación común.

**Antecedentes históricos, no reejecutados aquí.** Al retirar solo habitaciones de un K-means histórico K=2, semilla 99, el ARI fue −0,000026689 frente a la solución de cuatro variables: las medianas de superficie pasaron de 58,9/84,8 a 65,2/65,2 m² y las de antigüedad de 35/35 a 15/55 años. Aunque se verificaron la misma cohorte y valores físicos equivalentes, no se estableció identidad exacta con las etiquetas actuales.

Otro estudio histórico comparó diez submuestras emparejadas del 80 % —38.789 identificadores—, reestimando la escala y comparando solo identificadores comunes. Para K=2, el ARI mediano fue 0,999262, con rango observado 0,998525–0,999578; para K=7 fue 0,750169, rango 0,518660–0,986759. El peor Jaccard emparejado fue 0,998828 y 0,218184, respectivamente: es el mínimo entre grupos emparejados y repeticiones. Son rangos observados, no intervalos de confianza. La tabla completa K=2–8 y su procedencia están en 03, `final-posthoc-history`, transcripción estática de [docs/parcial_3_clustering.ipynb](docs/parcial_3_clustering.ipynb), celdas `comparacion-scatter`, `comparacion-tablas`, `sin-rooms-fit` y `preparacion-escala`; [docs/parcial_3_clustering_amplio.ipynb](docs/parcial_3_clustering_amplio.ipynb), `stability-helpers` y `stability-summary`; y [docs/informe_interpretativo_k2_k8.md](docs/informe_interpretativo_k2_k8.md).

Estos antecedentes no son entradas de ejecución del notebook actual ni validan la estabilidad de DBSCAN o GMM. La variación actual de parámetros no es remuestreo y las alternativas de preparación no se exploraron exhaustivamente. Una segmentación sería débil si dependiera fuertemente de decisiones razonables, presentara grupos pequeños o inestables, o careciera de diferencias interpretables; la evidencia disponible muestra algunas de esas cautelas, no prueba universal de ausencia de segmentos. Los tres notebooks actuales no reproducen todos los antecedentes históricos al ejecutarse.
