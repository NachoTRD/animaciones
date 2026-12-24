---
name: animaciones
description: Convierte cualquier video filmado en animación con 10 estilos (plastilina, anime, pixel art, vector, cómic, 3D, dibujo, low poly, acuarela y bloques tipo Lego) y transiciones animadas entre ellos, sin perder el audio. Usar siempre que la persona pase un video y pida ponerlo en estilo cómic, anime, dibujo animado, caricatura, pixel art, Lego, acuarela, plastilina o 3D; que pida "un efecto", "una animación" o "una transición copada" para un video, reel o TikTok; que quiera cambiar de estilo en un momento del video; o que diga "hacelo como el video del Lamborghini", aunque no nombre la skill. No usar para generar un video desde cero ni para cortar, subtitular o corregir color.
---

# Animaciones para tus videos

La persona trae un video y dice con sus palabras cómo lo quiere. Vos lo procesás con el script y le devolvés el archivo listo. Casi seguro no programa: no le muestres comandos ni errores crudos, y no le pidas que instale nada a mano.

## Cómo se usa

Todo sale de un solo comando. `<skill>` es la carpeta donde está este archivo.

```bash
bash "<skill>/scripts/animar.sh" "video.mp4" --muestra
```

Si responde `FALTAN HERRAMIENTAS`, es la primera vez: decile que se bajan unos 100 MB en `~/.animaciones`, esperá su OK, corré `animar.sh --instalar` y repetí el comando. El video se procesa en su computadora: no se sube a ningún lado.

| Lo que pide | Argumentos |
|---|---|
| No sabe qué estilo quiere | `--muestra` (una imagen con los 10; `--en 5` elige el segundo) |
| Todo el video en un estilo | `--estilo comic` |
| Cambiar de estilo en ciertos momentos | `--plan "0:original 3:comic 7.5:pixel 10:original"` |
| Pasar por los 10 | `--todos --cada 2` (en el orden de la lista de abajo; la transición va incluida en esos 2 segundos; `--arranque 1` deja un segundo sin efecto) |
| Mantener los colores de su video | `--colores video` (por defecto cada estilo trae su paleta: pixel y dibujo violetas, vector verde y crema, low poly frío, acuarela cálida) |
| Solo una parte | `--desde 4 --hasta 9` |
| Elegir dónde se guarda | `--salida "nombre.mp4"` (si no, queda al lado del original, terminado en `-comic.mp4` o `-animado.mp4`) |
| Revisar un resultado | `--mirar` sobre el video terminado: una imagen con 12 cuadros |

Estilos: `plastilina anime pixel vector comic 3d dibujo lowpoly acuarela bloques`, y `original` para dejarlo como se filmó. En `--plan`, los segundos cuentan desde el principio del pedazo elegido (también sirve `1:05:comic` para el minuto 1:05). "Dibujito", "dibujo animado" y "caricatura" son `dibujo`; "manga" es `anime`.

Cada estilo entra con su propia transición, que se pone sola: arranca 0,3 segundos antes del segundo pedido y termina 0,4 después. Son círculos (plastilina, vector), corte de katana (anime, original), píxeles que explotan (pixel), estallido (cómic), escáner (3D), pintura que chorrea (dibujo), triángulos que se rompen (low poly), pinceladas (acuarela) y ladrillos que caen (bloques).

## Pasos

1. **Encontrá el video.** Si no dio la ruta, buscá el más reciente en Descargas, Escritorio y Películas, y confirmá con el nombre.
2. **Elegí el estilo.** Si lo dijo, seguí. Si no, hacé `--muestra`, mirala vos y mostrásela con una recomendación. Es mucho más rápido elegir en una imagen que rehacer un video.
3. **Si habla de momentos** ("cuando digo X, pasalo a cómic"), necesitás el segundo exacto. Preguntalo, o transcribí el audio si tenés con qué. No lo adivines: una transición corrida se nota.
4. **Probá corto.** Si dura más de 20 segundos, procesá primero 4 o 5 con `--desde` y `--hasta` y mostráselos. El video entero tarda entre 2 y 5 veces lo que dura; corrélo en segundo plano y decile cuánto falta.
5. **Mirá el resultado antes de entregarlo.** Corré `--mirar` sobre el archivo terminado y abrí la imagen (para ver una transición de cerca, sumale `--desde` y `--hasta`). Fijate que se reconozca a la persona y que no haya cuadros negros.
6. **Entregá** la ruta del archivo en una línea, y ofrecé un solo cambio posible.

## Qué recomendar

- **Alguien hablando a cámara:** cómic, dibujo o pixel. Son los que mejor conservan la cara.
- **Persona lejos o fondo cargado:** pixel, dibujo o anime. Bloques, low poly y 3D borran los detalles chicos.
- **Paisajes, autos, comida, mascotas:** acuarela, low poly, vector o plastilina.
- **Varios estilos seguidos:** poné juntos los que contrastan. Cómic y dibujo se parecen y el cambio casi no se nota; cómic y pixel, o dibujo y 3D, sí.
- **Golpe corto de 1 o 2 segundos:** 3D y bloques lucen más como un momento que como video entero.
- Lo que más ayuda es una toma con buena luz y fondo simple. Si está muy oscura, decíselo.

Son filtros que siguen lo que se filmó, no una IA que redibuja la escena. No agregan ni sacan cosas ni cambian la cara: plastilina parece modelada y anime queda pintado, pero no va a parecer una película de estudio. Si espera eso, aclaráselo antes de procesar.

## Si algo falla

- **Falta Python:** pasale el enlace que muestra el comando. Es lo único que se instala a mano.
- **Tarda mucho o la computadora se traba:** `--lado 720` baja la calidad y `--nucleos 2` la deja respirar.
- **"Me cambió los colores" o "la marca no es violeta":** repetilo con `--colores video`.
- **Un estilo no queda bien:** probá otro con `--muestra --en <segundo>` en vez de insistir.
- El original nunca se pisa.
