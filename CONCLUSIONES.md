# Conclusiones del trabajo

En este trabajo buscamos agrupar publicaciones inmobiliarias según sus características físicas. Analizamos 48.487 publicaciones. Cada registro corresponde a un aviso y no comprobamos que cada uno represente una propiedad diferente.

Para formar los grupos usamos la superficie, la cantidad de habitaciones, la antigüedad y el piso relativo. Después observamos el precio, la ubicación y el acceso registrado al metro para describir los resultados. Esos datos no se usaron para formar los grupos.

Elegimos la solución de K-means con tres grupos y semilla 99 porque permite distinguir dos perfiles de tamaño parecido pero distinta antigüedad, además de otro de mayor superficie. La solución de dos grupos obtuvo un valor de silueta más alto, pero muestra menos detalle en esa diferencia de antigüedad. Elegir tres grupos nos resultó práctico para interpretar estos datos. Eso no significa que sea la mejor opción para todos los casos ni que existan exactamente tres mercados naturales.

## Los grupos encontrados

En los resultados usamos la mediana, que es el valor central cuando ordenamos los datos. No es un límite ni una característica que deban tener todos los avisos de un grupo. La antigüedad se mide al momento de la publicación.

| Grupo | Publicaciones | Superficie mediana | Habitaciones medianas | Antigüedad mediana | Precio total solicitado mediano |
| --- | --- | --- | --- | --- | --- |
| 0 - Menor superficie y mayor antigüedad | 17.013 (35,1 %) | 59,5 m² | 2 | 56 años | 9,6 millones de rublos |
| 1 - Menor superficie y menor antigüedad | 17.778 (36,7 %) | 59,3 m² | 2 | 15 años | 10,2 millones de rublos |
| 2 - Mayor superficie y más habitaciones | 13.696 (28,2 %) | 86 m² | 3 | 34 años | 14,9 millones de rublos |

El grupo 1 es más reciente en comparación con el grupo 0. Eso no significa que todas sus viviendas sean nuevas.

Los grupos 0 y 1 tienen tamaños y cantidades de habitaciones parecidos, pero una diferencia importante en la antigüedad. En el grupo 2, la mayor superficie y cantidad de habitaciones aparecen junto con un precio solicitado mediano más alto. Sin embargo, los rangos de precios se superponen y estas diferencias no permiten afirmar que el tamaño o la antigüedad causen un precio determinado.

Los precios son los importes totales pedidos en los avisos, no los valores finales de una venta. Como las publicaciones son de distintos años y no ajustamos los importes por inflación, tampoco podemos tomarlos como precios actuales ni usarlos directamente como tasaciones.

## Ubicación y acceso

La distancia mediana al centro está entre aproximadamente 13,2 y 13,3 km en los tres grupos. Además, los tres tienen publicaciones en cada una de las once zonas observadas. Por eso, con estos resúmenes no encontramos un grupo exclusivo del centro ni otro exclusivo de la periferia. Esto tampoco quiere decir que la ubicación no influya en el precio o en las diferencias entre avisos.

También revisamos el acceso al metro tal como figura en los datos. En la categoría `walk`, que representa alrededor del 20 % de cada grupo, la mediana es de 12 minutos en los tres. En `transport`, con cerca del 79 al 80 % de cada grupo, las medianas son de 51, 51 y 50 minutos para los grupos 0, 1 y 2, respectivamente. Comparamos los tiempos dentro de cada categoría, sin mezclarlas.

Estas etiquetas y tiempos provienen de los avisos. No verificamos recorridos y tampoco describen toda la accesibilidad urbana. Que las medianas y proporciones sean parecidas no significa que las distribuciones completas sean iguales.

## Para terminar

La clasificación podría servir para ordenar un catálogo y comparar publicaciones con características físicas semejantes. Es una posibilidad de uso, no un beneficio que hayamos medido. Tampoco alcanza para fijar precios automáticamente, recomendar compras o inversiones, medir la demanda o decidir qué zona es mejor.

Antes de usar estos resultados en decisiones reales haría falta revisar datos actuales, contrastarlos con precios de ventas concretadas y consultar a especialistas. No hicimos esas comprobaciones. Además, no verificamos el origen externo ni la licencia de los datos.

En síntesis, encontramos dos perfiles de tamaño parecido que se diferencian por su antigüedad y un tercero de mayor superficie. Los precios ayudan a describirlos, mientras que los resúmenes de ubicación y acceso no los separan claramente. La interpretación depende de las variables y decisiones que usamos en el análisis.

Los resultados de la solución elegida están en [03_clustering_final.ipynb](03_clustering_final.ipynb). Las preguntas originales, el desarrollo metodológico y las comparaciones anteriores se conservan en [CONCLUSIONES_TECNICAS.md](CONCLUSIONES_TECNICAS.md).
