# Un Transformer de bolsillo, con lápiz y calculadora

[Volver al recorrido de Stories](APRENDER.md#dentro-de-una-capa)

**Todo en este ejemplo es inventado.** No son logits de Tiznara. Usamos una capa, una cabeza, dos canales y tres tokens. Queremos saber qué ID ganará después de leer `A B`. Trabaja en radianes y redondea solo al mostrar. Si nunca has usado matrices, empieza con [el producto de tres filas](APRENDER.md#del-id-al-vector).

## Los pesos del juguete

| ID | Pieza | Fila del embedding | Fila del clasificador |
| ---: | --- | --- | --- |
| 0 | A | (1, 1) | (1, 1) |
| 1 | B | (1, −1) | (1, −1) |
| 2 | C | (−1, 0) | (−1, 0) |

- Compartimos la tabla de entrada y salida. Solo para este ejercicio no hay BOS, EOS ni tokenizador.
- Todas las normas tienen pesos (1, 1). Usamos `ε = 0` porque ningún vector normalizado es nulo. **No lo hagas en el motor**. Para `(a, b)`, divide ambas coordenadas por `√((a² + b²)/2)`.
- Q, K, V y la proyección de salida usan la matriz identidad: devuelven el mismo par. Solo Q y K pasan por RoPE.
- La FFN tiene una neurona: `Gate` y `Up` leen la primera coordenada `u` de la entrada normalizada. `Down` devuelve `(h, 0)` con `h = u² / (1 + exp(−u))`. Es el producto de `SiLU(u)` por `u`.

## Posición 0: consumir A

1. El embedding es `(1, 1)`. Su RMS es 1, así que Q, K y V empiezan iguales. El ángulo es 0. Guarda `K₀ = (1, 1)` y `V₀ = (1, 1)`.
2. Solo hay una clave permitida. La puntuación es `2/√2`, pero el softmax de **un solo** número siempre da 1. La mezcla es `(1, 1)` y la suma residual da `(2, 2)`.
3. Normalizar devuelve `(1, 1)`. La FFN añade `(0,731059, 0)` (primera coordenada ≈ 0,731059; segunda, cero). El residual queda en `(2,731059; 2)`.
4. El clasificador favorecería A: ambas coordenadas son positivas, y dividir por la RMS no cambia los signos ni el ganador. Pero B ya forma parte de la entrada. No sustituimos B por una predicción.

**Antes de continuar:** tapa el resto del cálculo. ¿Qué números de A se necesitan en la atención del segundo paso? Solo K₀ y V₀. Ni el residual final de A ni su consulta.

## Posición 1: consumir B

La fila `(1, −1)` también tiene RMS 1. Para el único par de canales, el ángulo RoPE es 1 radián. Escribe `c = cos(1)` y `s = sin(1)`. A partir de aquí usamos punto decimal en las cuentas en bloque.

```text
Rotar (a,b) = (a·c − b·s, a·s + b·c)
Q₁ = K₁     = (c + s, s − c) ≈ (1.381773, 0.301169)
V₁          = (1, −1)                       ← no se gira

Caché antes de mezclar:
posición         K                       V
    0          (1, 1)                  (1,  1)
    1          (1.381773, 0.301169)    (1, −1)
```

La consulta actual compara **ambas** claves. Con dos canales se divide por `√2`, no por el número de tokens.

```text
score₀ = Q₁·K₀ / √2 = 2·sin(1) / √2 ≈ 1.190020
score₁ = Q₁·K₁ / √2 = 2 / √2        ≈ 1.414214

Después de restar el máximo y exponenciar: (0.799160, 1)
Dividir por la suma:                       (0.444185, 0.555815)

mezcla = 0.444185·(1,1) + 0.555815·(1,−1) = (1, −0.111630)
x      = (1,−1) + mezcla                   = (2, −1.111630)
```

El primer canal de ambos valores era 1: cualquier mezcla con pesos que sumen 1 tiene que conservarlo. El segundo queda algo por debajo de cero porque B recibe más peso.

## De la FFN al ganador

```text
RMS(x)               ≈ 1.617980
normalizado          ≈ (1.236109, −0.687048)
u                    ≈ 1.236109
h = u² / (1+exp(−u)) ≈ 1.183999
x + (h,0)            ≈ (3.183999, −1.111630)   ← suma sobre x sin normalizar
RMS final            ≈ 2.384698
vector final         ≈ (1.335179, −0.466151)

ID 0:  1.335179 − 0.466151 =  0.869028
ID 1:  1.335179 + 0.466151 =  1.801330   ← máximo
ID 2: −1.335179            = −1.335179
```

**Gana B, ID 1.** Si pedimos otro token, se consumirá ese 1 en la posición 2. Aunque la fila de entrada vuelva a ser la misma, la rotación y la caché ya no serán las mismas.

## Dos comprobaciones

1. **¿Por qué `Q₁·K₁` da 2?** La rotación conserva la longitud: `(c+s)² + (s−c)² = 2(c²+s²) = 2`. Si da otra cosa, comprueba los signos y si guardaste la primera coordenada antes de sobrescribirla.
2. **¿Qué pasaría si olvidaras A?** El único peso sería 1. La mezcla sería `(1, −1)` y el primer residual `(2, −2)`. El ID ganador seguiría siendo B aunque los logits cambiarían. Por eso [el verificador](../src/Sources/Main.twin#L250) compara también las puntuaciones.

Vuelve a [Forward](../src/Sources/Transformer.twin#L21) y busca, en orden, `ReadEmbeddingRow`, `ApplyRoPE`, `Attention`, las dos llamadas a `AddResidual` y `model.Classifier`. Ya has calculado cada una en pequeño.
