#!/usr/bin/env python3
"""Aplica 10 estilos de animación, con sus transiciones, a cualquier video filmado.

  efectos.py video.mp4 --muestra                       una hoja con los 10 estilos para elegir
  efectos.py video.mp4 --estilo comic                  todo el video en un estilo
  efectos.py video.mp4 --plan "0:original 2:comic 5:pixel"   cambia de estilo en esos segundos, con transición
  efectos.py video.mp4 --todos --cada 2                pasa por los 10, uno cada 2 segundos
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import argparse, io, math, re, shutil, subprocess, sys, time
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from scipy.cluster.vq import kmeans2

ESTILOS = ["plastilina", "anime", "pixel", "vector", "comic", "3d", "dibujo", "lowpoly", "acuarela", "bloques"]
NOMBRES = dict(zip(ESTILOS, ["Plastilina", "Anime", "Pixel art", "Vector", "Cómic", "3D", "Dibujo", "Low poly", "Acuarela", "Bloques"]))
# Cuadros por segundo de cada estilo: la animación hecha a mano no se mueve a 30, y eso es la mitad del efecto.
RITMO = {"plastilina": 12, "anime": 12, "pixel": 12, "vector": 24, "comic": 12, "3d": 30, "dibujo": 12, "lowpoly": 15, "acuarela": 10, "bloques": 15}
ALIAS = {"cómic": "comic", "comics": "comic", "pixelart": "pixel", "pixel-art": "pixel", "cartoon": "dibujo", "caricatura": "dibujo", "dibujito": "dibujo", "dibujitos": "dibujo", "dibujos": "dibujo", "dibujoanimado": "dibujo", "dibujosanimados": "dibujo", "pixeles": "pixel", "píxeles": "pixel", "historieta": "comic", "manga": "anime", "low-poly": "lowpoly", "lego": "bloques", "ladrillos": "bloques", "acuarelas": "acuarela", "watercolor": "acuarela", "clay": "plastilina", "claymation": "plastilina", "animacion3d": "3d", "alambre": "3d", "wireframe": "3d", "normal": "original", "nada": "original"}
F32 = np.float32

# ---------------------------------------------------------------- herramientas
_P = {}
def lum(a): return a[..., 0] * .299 + a[..., 1] * .587 + a[..., 2] * .114
def g(a, s): return nd.gaussian_filter(a, (s, s, 0) if a.ndim == 3 else s, mode="nearest", truncate=3)
def rampa(x, a, b): return np.clip((x - a) / (b - a), 0, 1)
def satura(a, k):
    """sube el color, pero poco si el video ya es colorido"""
    k = 1 + (k - 1) * _P.get("viv", 1) if k > 1 else k; l = lum(a)[..., None]; return np.clip(l + (a - l) * k, 0, 1)
def hexa(h): return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], F32) / 255
def tam(a, w, h, modo=Image.BILINEAR):
    if a.ndim == 2: return np.asarray(Image.fromarray(a.astype(F32), "F").resize((w, h), modo))
    return np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).resize((w, h), modo), F32) / 255
@lru_cache(64)
def ruido(h, w, s, semilla):
    """ruido suave de tamaño s, entre -1 y 1"""
    q = np.random.default_rng(semilla); n = q.standard_normal((max(2, int(h / s) + 3), max(2, int(w / s) + 3))).astype(F32)
    r = np.asarray(Image.fromarray(n, "F").resize((w, h), Image.BICUBIC)); return np.clip(r / 1.6, -1, 1)
@lru_cache(8)
def malla_xy(h, w): return np.mgrid[0:h, 0:w].astype(F32)
def kuwahara(a, r):
    """aplana las zonas y respeta los bordes: es lo que convierte una filmación en pintura"""
    k = r + 1; m = nd.uniform_filter(a, (k, k, 0), mode="nearest"); l = lum(a)
    ml = nd.uniform_filter(l, k, mode="nearest"); v = nd.uniform_filter(l * l, k, mode="nearest") - ml * ml
    d = r // 2 + 1; h, w = l.shape; P = lambda z: np.pad(z, ((d, d), (d, d)) + ((0, 0),) * (z.ndim - 2), mode="edge"); mp, vp = P(m), P(v)
    mejor = None
    for dy, dx in ((0, 0), (0, 2 * d), (2 * d, 0), (2 * d, 2 * d)):
        vv = vp[dy:dy + h, dx:dx + w]; mm = mp[dy:dy + h, dx:dx + w]
        if mejor is None: mejor, sale = vv.copy(), mm.copy()
        else: c = vv < mejor; mejor[c] = vv[c]; sale[c] = mm[c]
    return sale
def aplana(a, w, h, r1, r2, u):
    c = tam(a, w, h); b = kuwahara(kuwahara(c, max(2, int(r1 * u))), max(2, int(r2 * u))); c = g(c, .7 * u); return b + (c - b) * rampa(np.abs(lum(c) - lum(b)), .09, .20)[..., None]
def tinta(l, s, a, b):
    """líneas donde la imagen se oscurece de golpe"""
    return rampa(g(l, s * 2.2) - g(l, s), a, b)
def croma(x): l = lum(x)[..., None]; return l + (x - l) * 2.2
def etiquetas(b, pal, limpio):
    """cada píxel al color de la paleta más cercano, sin manchitas sueltas"""
    d = ((croma(b)[..., None, :] - croma(pal)) ** 2).sum(-1); q = np.exp(-d * 70).astype(F32); q /= q.sum(-1, keepdims=True) + 1e-6
    return np.stack([g(q[..., k], limpio) for k in range(len(pal))], -1)
# Colores propios de cada estilo: (tonos de oscuro a claro, cuánto pesan, cuánto queda del color original).
# La piel y los amarillos se tocan menos, para que la persona y lo que resalta sigan siendo lo que miran.
COLOR = {
    "pixel": (("060416", "150b3d", "2c1b72", "5a35b8", "ff7ac8"), .88, .75),
    "vector": (("173f38", "2f6f5c", "8fb498", "f3e6c4", "fbf3e0"), .90, .35),
    "comic": (("120d10", "17525c", "2f97a3", "f0dfae", "fff4d6"), .55, .95),
    "dibujo": (("2a1050", "4a2c9c", "a04cc4", "ff9ec4", "ffe9d0"), .74, .80),
    "lowpoly": (("1c3555", "4f7fae", "8fb9dc", "d5e6f4", "ffffff"), .55, .85),
    "acuarela": (("4a3a36", "8c7a68", "c9b48e", "efe0bd", "fdf6e4"), .46, 1.0),
    "anime": (("1d2a63", "3f63c4", "86b2ee", "e2efff", "ffffff"), .22, 1.0),
    "plastilina": (("3a3a42", "5d8199", "8fb9c9", "e6dcc6", "fff6e6"), .30, 1.0),
    "bloques": (("16202e", "1f5fae", "58a6e0", "dfe9f0", "ffffff"), .18, 1.2),
}
def color_estilo(x, s):
    if s not in COLOR: return x
    ton, k, queda = COLOR[s]; l = lum(x); T = np.stack([hexa(c) for c in ton]); G = np.stack([np.interp(l, [0, .25, .5, .78, 1], T[:, c]) for c in range(3)], -1).astype(F32)
    cal = np.clip((x[..., 0] - x[..., 2]) * 4.2 - .20, 0, 1) * np.clip(1.6 - np.abs(x[..., 1] - (x[..., 0] * .72 + x[..., 2] * .28)) * 3.2, 0, 1); ver = np.clip((x[..., 1] - np.maximum(x[..., 0], x[..., 2])) * 5, 0, 1); w = (k * (1 - .86 * cal) * (1 - .62 * ver))[..., None]
    return np.clip(x * (1 - w) + (G + (x - l[..., None]) * queda * .45) * w + (x - l[..., None]) * max(0, queda - 1) * (1 - w), 0, 1)
def corre(a, dx, dy):
    y, x = malla_xy(*a.shape[:2]); yy, xx = np.clip(y + dy, 0, a.shape[0] - 1).astype(np.int32), np.clip(x + dx, 0, a.shape[1] - 1).astype(np.int32); return a[yy, xx]

# ---------------------------------------------------------------- los 10 estilos: reciben la imagen (0 a 1), el número de cuadro y las paletas del video
def plastilina(a, i, P):
    H, W = a.shape[:2]; h, w = H // 2, W // 2; u = min(W, H) / 1080; s = i % 5
    b = aplana(a, w, h, 7, 5, u); f = g(croma(b), 2.0 * u); gr = np.sqrt((np.gradient(f, axis=0) ** 2 + np.gradient(f, axis=1) ** 2).sum(-1)) * u
    borde = gr > .060; borde = nd.binary_opening(borde, iterations=1) if u > .6 else borde; R = 13 * u; d = np.minimum(nd.distance_transform_edt(~borde).astype(F32) / R, 1); inflado = g(np.sqrt(1 - (1 - d) ** 2), 1.6 * u)
    huella = np.sin((malla_xy(h, w)[0] * .8 + malla_xy(h, w)[1] * .3 + ruido(h, w, 60 * u, 40) * 34 * u) * 1.15 / max(u, .4)) * np.clip(ruido(h, w, 90 * u, 41 + s), 0, 1)
    alto = inflado * 5.5 * u + ruido(h, w, 34 * u, s) * 3.2 * u + ruido(h, w, 11 * u, 20 + s) * 1.0 * u + huella * .25 * u + g(lum(b), 6 * u) * 13 * u; alto = g(alto, 1.9 * u); gy, gx = np.gradient(alto)
    luz = (.72 - gx * .55 + gy * .62) / np.sqrt(1 + gx * gx + gy * gy); brillo = np.clip(luz - .92, 0, 1) ** 1.5 * .55; c = satura(np.clip(b * .92 + .08, 0, 1), 1.55); c = c * (.50 + .70 * np.clip(luz, 0, 1.3))[..., None] + brillo[..., None]
    return tam(np.clip(c * (1 - .26 * (1 - g(inflado, 1.3 * u)))[..., None], 0, 1), W, H, Image.BICUBIC)

def anime(a, i, P):
    H, W = a.shape[:2]; h, w = H // 2, W // 2; u = min(W, H) / 1080
    b = aplana(a, w, h, 6, 4, u); l = lum(b); L = g(l, 1.2 * u)
    niveles = np.array([.13, .40, .66, .90], F32); cortes = (.24, .47, .72); t = np.full_like(L, niveles[0])
    for n, c in zip(np.diff(niveles), cortes): t += n * rampa(L, c - .012, c + .012)
    c = b * ((t * .72 + L * .28) / (l + .02))[..., None]; c = satura(np.clip(c, 0, 1), 1.55)
    frio, calido = hexa("5b6fd6"), hexa("fff0d0"); k = rampa(L, .0, .55)[..., None]; c = c * (1 - .26 * (1 - k)) + frio * .20 * (1 - k); c = c * (1 - .13 * k) + calido * c * .16 * k
    c = tam(np.clip(c, 0, 1), W, H, Image.BICUBIC); ln = tinta(g(lum(a), .8 * u), 1.5 * u, .020, .055)
    c = c * (1 - ln[..., None] * .86) + hexa("231a3a") * ln[..., None] * .86
    chico = tam(c, W // 8, H // 8); br = tam(np.clip(g(np.clip(chico - .62, 0, 1), 7 * u), 0, 1), W, H); y, x = malla_xy(H, W)
    rayo = np.clip(1 - np.abs((x + y * .55) / (W + H * .55) - .30) / .13, 0, 1) * .075
    return np.clip(c + br * .75 + rayo[..., None] * calido, 0, 1)

BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], F32) / 16 - .47
def pixel(a, i, P):
    H, W = a.shape[:2]; n = 150; c = max(2, round(min(W, H) / n)); w, h = W // c + 1, H // c + 1
    b = np.pad(a, ((0, h * c - H), (0, w * c - W), (0, 0)), mode="edge").reshape(h, c, w, c, 3); b = b.mean((1, 3)); l = lum(b)
    nit = b + (b - g(b, 1.0)) * 1.1; nit = P["neon"](nit); nit = nit + np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w, None] * .085
    pal = P["palneon"]; o = pal[((nit[..., None, :] - pal) ** 2).sum(-1).argmin(-1)]
    o = np.repeat(np.repeat(o, c, 0), c, 1)[:H, :W]; f = np.ones((H, W, 1), F32); f[::c] = .90; f[:, ::c] *= .94
    return o * f

def vector(a, i, P):
    H, W = a.shape[:2]; h, w = H // 2, W // 2; u = min(W, H) / 1080
    b = aplana(a, w, h, 5, 4, u); q = etiquetas(b, P["pal9"], 1.3 * u)
    Q = np.stack([tam(q[..., k], W, H, Image.BICUBIC) for k in range(q.shape[-1])], -1); Q = np.clip(Q, 0, None); Q = (Q / (Q.max(-1, keepdims=True) + 1e-6)) ** 26; Q /= Q.sum(-1, keepdims=True)
    return np.clip(Q @ P["plano9"], 0, 1)

def comic(a, i, P):
    H, W = a.shape[:2]; h, w = H // 2, W // 2; u = min(W, H) / 1080
    b = aplana(a, w, h, 6, 4, u); b = tam(b, W, H, Image.BICUBIC); L = g(lum(b), 1.5 * u)
    c = satura(b, 1.75); t = .30 + .34 * rampa(L, .20, .225) + .30 * rampa(L, .47, .495) + .14 * rampa(L, .74, .765); c = np.clip(c / (L[..., None] + .03) * t[..., None] * (.55 + .5 * L[..., None]) * 1.35, 0, 1)
    y, x = malla_xy(H, W); p = 9.5 * u; r = np.hypot(((x + y) / 1.414) % p - p / 2, ((x - y) / 1.414) % p - p / 2)
    osc = rampa(.62 - L, 0, .5); punto = rampa(p * .56 * np.sqrt(osc) - r, -.6, .6) * (L < .66) * (L > .10); c = c * (1 - punto[..., None] * .42)
    luz = rampa(p * .33 - r, -.6, .6) * rampa(L, .70, .8); c = c + (1 - c) * (luz * .35)[..., None]
    j = i % 3; ln = tinta(g(lum(a), 1.0 * u), 2.4 * u, .016, .030); ln = corre(ln, ruido(H, W, 34 * u, 60 + j) * 2.2 * u, ruido(H, W, 34 * u, 70 + j) * 2.2 * u); negro = np.maximum(ln, rampa(.15 - L, 0, .02))
    m = max(1, int(2.5 * u)); c = np.stack([np.pad(c[..., 0], ((0, 0), (m, 0)), mode="edge")[:, :-m], c[..., 1], np.pad(c[..., 2], ((0, 0), (0, m)), mode="edge")[:, m:]], -1)
    papel = hexa("fff4dc") * (1 + ruido(H, W, 2.2, 80)[..., None] * .03); return np.clip(c * papel * (1 - negro[..., None]) + hexa("120d10") * negro[..., None], 0, 1)

def dibujo(a, i, P):
    H, W = a.shape[:2]; h, w = H // 2, W // 2; u = min(W, H) / 1080
    b = aplana(a, w, h, 7, 5, u); q = etiquetas(b, P["paldib"], 2.0 * u)
    Q = np.stack([tam(q[..., k], W, H, Image.BICUBIC) for k in range(q.shape[-1])], -1); lab = Q.argmax(-1); Q = np.clip(Q, 0, None); Q = (Q / (Q.max(-1, keepdims=True) + 1e-6)) ** 22; Q /= Q.sum(-1, keepdims=True)
    pal = satura(np.clip(P["paldib"] * 1.16 + .03, 0, 1), 1.75); c = Q @ pal; ln = tinta(g(lum(a), 1.3 * u), 3.2 * u, .017, .028)
    j = i % 4; ln = corre(ln, ruido(H, W, 60 * u, 90 + j) * 3.2 * u, ruido(H, W, 60 * u, 100 + j) * 3.2 * u); ln = np.clip(g(ln, 1.1 * u) * 1.9 - .22, 0, 1)
    return np.clip(c * (1 - ln[..., None]) + hexa("23102f") * ln[..., None], 0, 1)

def _red(a, celda, fuerza):
    """malla de triángulos que se pega a los bordes de lo que hay en la imagen, sin saltar de un cuadro a otro"""
    H, W = a.shape[:2]; k = 4; l = g(lum(tam(a, W // k, H // k)), 1.1); gy, gx = np.gradient(l); m = np.hypot(gx, gy); m = m / (np.percentile(m, 98) + 1e-4)
    nx, ny = int(W / celda) + 2, int(H / celda) + 2; q = np.random.default_rng(7); X, Y = np.meshgrid(np.linspace(0, W, nx), np.linspace(0, H, ny)); cx, cy = W / (nx - 1), H / (ny - 1)
    J = q.uniform(-.26, .26, (2, ny, nx)); X = X + J[0] * cx; Y = Y + J[1] * cy; r = np.linspace(-.42, .42, 9); dx, dy = np.meshgrid(r * cx, r * cy); dx, dy = dx.ravel(), dy.ravel()
    sx, sy = X[..., None] + dx, Y[..., None] + dy; v = m[np.clip(sy / k, 0, m.shape[0] - 1).astype(int), np.clip(sx / k, 0, m.shape[1] - 1).astype(int)] * fuerza; pz = np.exp(np.clip(v, 0, 2.2) * 3.2 - (dx ** 2 + dy ** 2) / (cx * cy) * 5.0)
    X = (sx * pz).sum(-1) / pz.sum(-1); Y = (sy * pz).sum(-1) / pz.sum(-1); X[:, 0], X[:, -1], Y[0], Y[-1] = 0, W, 0, H
    V = np.stack([X, Y], -1); A, B, C, D = V[:-1, :-1], V[:-1, 1:], V[1:, 1:], V[1:, :-1]; par = (np.add.outer(np.arange(ny - 1), np.arange(nx - 1)) % 2 == 0)[..., None, None]
    t1 = np.where(par, np.stack([A, B, C], -2), np.stack([A, B, D], -2)); t2 = np.where(par, np.stack([A, C, D], -2), np.stack([B, C, D], -2)); return np.concatenate([t1.reshape(-1, 3, 2), t2.reshape(-1, 3, 2)])
def _pinta(T, W, H, col=None):
    im = Image.new("I" if col is None else "RGB", (W, H)); d = ImageDraw.Draw(im)
    for n, t in enumerate(T): d.polygon([tuple(p) for p in t], fill=n if col is None else tuple(col[n]))
    return np.asarray(im)
def lowpoly(a, i, P):
    H, W = a.shape[:2]; u = min(W, H) / 1080; T = _red(a, 30 * u, 1.0); k = 2; id_ = _pinta(T / k, W // k, H // k).ravel(); b = aplana(a, W // k, H // k, 6, 4, u).reshape(-1, 3); n = np.bincount(id_, minlength=len(T)) + 1e-3
    c = np.stack([np.bincount(id_, b[:, q], len(T)) / n for q in range(3)], -1).astype(F32); faceta = np.random.default_rng(3).uniform(-.055, .055, len(T)).astype(F32)
    c = satura(np.clip((c - .5) * 1.12 + .52, 0, 1), 1.45); c = np.clip(c * (1 + faceta[:, None] * 1.3) + faceta[:, None] * .12, 0, 1); im = Image.fromarray(_pinta(T * 1.5, int(W * 1.5), int(H * 1.5), (c * 255).astype(int)).astype(np.uint8)).resize((W, H), Image.LANCZOS)
    return np.asarray(im, F32) / 255

def tresd(a, i, P):
    """el modelo 3D antes de pintarlo: la escena en malla, encendida según la luz, con un escáner que la recorre"""
    H, W = a.shape[:2]; u = min(W, H) / 1080; T = _red(a, 17 * u, 1.3); l = lum(tam(a, W // 4, H // 4)); l = g(l, .8); med = g(l, 26 * u); l = np.clip(.46 + (l - med) * 1.55 + (med - .46) * .55, 0, 1)
    cen = T.mean(1); L = l[np.clip(cen[:, 1] / 4, 0, l.shape[0] - 1).astype(int), np.clip(cen[:, 0] / 4, 0, l.shape[1] - 1).astype(int)]; y = cen[:, 1] / H; barr = ((i / 75.0) % 1.4) - .2; cerca = np.exp(-((y - barr) / .05) ** 2)
    ch = tam(a, W // 4, H // 4); e = np.hypot(*np.gradient(g(lum(ch), .7))) * 9; e = np.clip(nd.maximum_filter(e, 3), 0, 1); iy, ix = np.clip(cen[:, 1] / 4, 0, l.shape[0] - 1).astype(int), np.clip(cen[:, 0] / 4, 0, l.shape[1] - 1).astype(int); q = g(ch, 1.5)[iy, ix]; E = e[iy, ix]
    cal = np.clip((q[:, 0] - q[:, 2]) * 5.0 - .35, 0, 1) * np.clip(1.5 - np.abs(q[:, 1] - (q[:, 0] * .72 + q[:, 2] * .28)) * 3, 0, 1); T3 = hexa("2fc4f5") * (1 - cal[:, None]) + hexa("ffd21f") * cal[:, None]
    C = hexa("050d26") + T3 * (.05 + .36 * L ** 1.4 + cal * (.46 * L ** 1.5 + .04))[:, None]; Li = hexa("050d26") + T3 * (.10 + .30 * L ** 1.3 + .75 * E + cal * (.16 + .34 * L))[:, None]
    cara = np.clip(C + T3 * cerca[:, None] * .2, 0, 1); lin = np.clip(Li + cerca[:, None] * .35, 0, 1); k = 1.5; an = max(1, round(1.25 * u * k)); im = Image.new("RGB", (int(W * k), int(H * k))); d = ImageDraw.Draw(im); Z = T * k
    for t, q in zip(Z, (cara * 255).astype(int)): d.polygon([tuple(p) for p in t], fill=tuple(q))
    for n in np.argsort(lin.sum(1)): t = Z[n]; d.line([tuple(t[0]), tuple(t[1]), tuple(t[2]), tuple(t[0])], fill=tuple((lin[n] * 255).astype(int)), width=an)
    o = np.asarray(im.resize((W, H), Image.LANCZOS), F32) / 255; ch = tam(o, W // 4, H // 4); o = o + tam(np.clip(g(np.clip(ch - .45, 0, 1), 3.4 * u), 0, 1), W, H) * .7; yy = malla_xy(H, W)[0] / H
    return np.clip(o + (np.exp(-((yy - barr) / .0022) ** 2) * .8)[..., None] * hexa("46d6ef"), 0, 1)

def acuarela(a, i, P):
    H, W = a.shape[:2]; h, w = H // 2, W // 2; u = min(W, H) / 1080; s = i % 3
    b = aplana(a, w, h, 9, 6, u); b = corre(b, ruido(h, w, 22 * u, 110) * 5 * u, ruido(h, w, 22 * u, 111) * 5 * u); L = lum(b)
    c = satura(b, 1.45); c = 1 - (1 - np.clip(c * 1.08 + .07, 0, 1)) * .82; gy, gx = np.gradient(g(L, 1.6 * u)); borde = np.clip(np.hypot(gx, gy) * 7, 0, 1); c = c * (1 - borde[..., None] * .42)
    agua = ruido(h, w, 70 * u, 120) * .5 + ruido(h, w, 24 * u, 121 + s) * .3; c = c + (1 - c) * (np.clip(agua, 0, 1) * .34)[..., None]; c = c * (1 + np.clip(agua, -1, 0) * .16)[..., None]; c = tam(np.clip(c, 0, 1), W, H, Image.BICUBIC)
    lap = tinta(g(lum(a), 1.0 * u), 1.7 * u, .018, .06) * (.62 + .38 * ruido(H, W, 3 * u, 130 + s)); c = c * (1 - lap[..., None] * .55) + hexa("4a3226") * lap[..., None] * .55
    papel = 1 + ruido(H, W, 2.4, 140) * .045 + ruido(H, W, 6, 141) * .03; y, x = malla_xy(H, W); m = np.minimum(np.minimum(x, W - x), np.minimum(y, H - y)) / u + ruido(H, W, 46 * u, 142) * 26 + ruido(H, W, 11 * u, 143) * 9; m = rampa(m, 30, 40)[..., None]
    return np.clip((c * m + hexa("fbf3e2") * (1 - m)) * papel[..., None], 0, 1)

LEGO = np.stack([hexa(h) for h in "f4f4f0 a3a2a4 635f61 1b2a34 c4281b 7b2e2f f5cd2f f2a93b da8540 a05f34 5a3a22 d7c59a cc8e68 eab891 958a73 287f46 4b974a a4bd47 0d69ab 6e99c9 b4d2e3 203a56 6b327b e59bb5 3f9fdc 7cc3ec 8a9099".split()])
@lru_cache(4)
def _pieza(c):
    y, x = np.mgrid[0:c, 0:c].astype(F32) + .5; r = np.hypot(x - c / 2, y - c / 2); R = c * .31; m = np.ones((c, c), F32); som = np.hypot(x - c / 2 - c * .07, y - c / 2 - c * .09); m -= .30 * rampa(R * 1.12 - som, -1, 1) * (1 - rampa(R - r, -.7, .7))
    tapa = rampa(R - r, -.7, .7); m += tapa * .07; aro = rampa(R - r, -.7, .7) * (1 - rampa(R * .80 - r, -.8, .8)); m += aro * (-(x - c / 2) - (y - c / 2)) / c * .75; m[0] += .12; m[:, 0] += .07; m[-1] -= .24; m[:, -1] -= .20; return m
def bloques(a, i, P):
    H, W = a.shape[:2]; c = max(6, round(min(W, H) / 58)); w, h = W // c + 1, H // c + 1; b = np.pad(a, ((0, h * c - H), (0, w * c - W), (0, 0)), mode="edge").reshape(h, c, w, c, 3).mean((1, 3))
    b = np.clip(b + (b - g(b, 1.2)) * .7, 0, 1); b = satura(np.clip(b * .94 + .02, 0, 1), 1.3); pes = np.array([.9, 1.25, .8], F32); o = LEGO[(((b[..., None, :] - LEGO) * pes) ** 2).sum(-1).argmin(-1)]
    v = np.random.default_rng(5).uniform(-.03, .03, (h, w, 1)).astype(F32); o = np.clip(o * (1 + v), 0, 1); o = np.repeat(np.repeat(o, c, 0), c, 1)[:H, :W]; m = np.tile(_pieza(c), (h, w))[:H, :W, None]; return np.clip(o * m + np.clip(m - 1, 0, 1) * .22, 0, 1)

HACER = dict(plastilina=plastilina, anime=anime, pixel=pixel, vector=vector, comic=comic, dibujo=dibujo, lowpoly=lowpoly, acuarela=acuarela, bloques=bloques); HACER["3d"] = tresd

# ---------------------------------------------------------------- transiciones: A sale, B entra, t de 0 a 1
def _m(W, H): im = Image.new("L", (W, H)); return im, ImageDraw.Draw(im)
def _mez(A, B, m): m = (np.asarray(m, F32) / 255 if not isinstance(m, np.ndarray) else m)[..., None]; return A * (1 - m) + B * m
def _sal(t, a, b): x = min(1, max(0, (t - a) / (b - a))); return x * x * (3 - 2 * x)
def katana(A, B, t, i):
    H, W = A.shape[:2]; y0, y1 = H * .40, H * .62; d = np.array([W, y0 - y1]); im, dr = _m(W, H); dr.polygon([(0, 0), (W, 0), (W, y0), (0, y1)], fill=255); arr = np.asarray(im, F32)[..., None] / 255
    X = A if t > .3 or t < .1 else np.repeat(rampa(lum(A), .3, .62)[..., None], 3, -1); ab = max(0, (t - .3) / .7) ** 2; ex = 14 * W / 1080 * _sal(t, .22, .34); o = B.copy()
    for sig, m in ((-1, arr), (1, 1 - arr)):
        dy = int(sig * (ex + ab * H * .75)); dx = int(-sig * (ex + ab * W * .10)); S, M = np.zeros_like(A), np.zeros((H, W, 1), F32); ys, yd = (slice(max(0, -dy), min(H, H - dy)), slice(max(0, dy), min(H, H + dy))); xs, xd = (slice(max(0, -dx), min(W, W - dx)), slice(max(0, dx), min(W, W + dx)))
        if ys.stop > ys.start: S[yd, xd] = X[ys, xs]; M[yd, xd] = m[ys, xs]
        o = o * (1 - M) + S * M
    if t < .5:
        f = _sal(t, 0, .2); im, dr = _m(W, H); q = (W - W * 1.05 * f, y0 + (y1 - y0) * 1.05 * f); g_ = 15 * W / 1080 * (1 - _sal(t, .3, .5)); cx, cy = (W + q[0]) / 2, (y0 + q[1]) / 2; dr.polygon([(W, y0), (cx, cy - g_), q, (cx, cy + g_)], fill=255); m = np.asarray(im, F32) / 255
        o = np.clip(o + g(tam(m, W // 4, H // 4), 5).repeat(4, 0).repeat(4, 1)[:H, :W, None] * hexa("7fd4ff") * .9 if W % 4 == 0 and H % 4 == 0 else o, 0, 1) * (1 - m[..., None]) + m[..., None]
    return o
def pixela(A, B, t, i):
    H, W = A.shape[:2]; X = A if t < .5 else B; k = 1 - abs(t - .5) * 2; c = max(1, int(round((W / 9) * k ** 2.2)))
    if c < 3: return X
    w, h = max(1, W // c + 1), max(1, H // c + 1); o = tam(X, w, h, Image.BOX); q = np.random.default_rng(i // 3); m = q.random((h, w)) < .16 * k; o = o.copy(); pal = np.stack([hexa(z) for z in ("5ff0ff", "ff4fa3", "7a3cff", "ffe14d")]); o[m] = pal[q.integers(0, 4, m.sum())]; return np.repeat(np.repeat(o, c, 0), c, 1)[:H, :W]
def _circ(W, H, r): y, x = malla_xy(H, W); return rampa(r - np.hypot(x - W / 2, y - H / 2), -1, 1)
def circulos(A, B, t, i, cols=("1f4a40", "f0a05a", "f6ecd2", "c5563a")):
    H, W = A.shape[:2]; R = math.hypot(W, H) / 2 * 1.05; o = A
    for n, c in enumerate(cols): o = _mez(o, hexa(c), _circ(W, H, R * _sal(t, n * .07, .62 + n * .07)))
    return _mez(o, B, _circ(W, H, R * _sal(t, .30, .97)))
def _estr(W, H, r, gi):
    im, d = _m(W, H); q = np.random.default_rng(4).random(36); d.polygon([(W / 2 + math.cos(n / 36 * math.tau + gi) * (r if n % 2 else r * (1.42 + .34 * q[n])), H / 2 + math.sin(n / 36 * math.tau + gi) * (r if n % 2 else r * (1.42 + .34 * q[n]))) for n in range(36)], fill=255); return im
def explosion(A, B, t, i):
    H, W = A.shape[:2]; R = math.hypot(W, H) / 2 * 1.08; r = np.interp(t, [0, .2, .42, 1], [0, .26, .30, 1]) * R; gi = .05 if i // 4 % 2 else -.05; e = W * .10; o = A
    for k, c in ((1.34, "140f0d"), (1.27, "e0402c"), (1.14, "140f0d"), (1.09, "ffd21f"), (1.025, "140f0d")): o = _mez(o, hexa(c), _estr(W, H, r * k + (k - 1) * e * 2.2, gi)) if r > 1 else o
    return _mez(o, B, _estr(W, H, r, gi)) if r > 1 else o
def escaner(A, B, t, i, M=None):
    H, W = A.shape[:2]; x = np.abs(malla_xy(H, W)[1] - W / 2); a, b = _sal(t, 0, .6) * W * .54, _sal(t, .42, 1) * W * .54; o = _mez(A, M, rampa(a - x, 0, 1)); o = _mez(o, B, rampa(b - x, 0, 1)); s = W / 1080
    for q, c in ((a, "39d0ff"), (b, "ffb545")):
        if 0 < q < W * .53: o = o + (np.exp(-np.abs(x - q) / (26 * s)) * .9)[..., None] * hexa(c) + (np.abs(x - q) < 4 * s)[..., None]
    return np.clip(o, 0, 1)
def pintura(A, B, t, i):
    H, W = A.shape[:2]; x = np.arange(W) / W; y = malla_xy(H, W)[0]; o = A
    def frente(tt, s): q = np.random.default_rng(s); n = 9; k = np.clip((x * n).astype(int), 0, n - 1); f = x * n - k; h = q.uniform(.05, .26, n); return (-.34 + 1.42 * max(0, min(1, tt)) ** 1.5 + h[k] * np.sqrt(np.clip(1 - ((f - .5) / .47) ** 2, 0, 1)) ** .8) * H
    for n, c in enumerate(("ff7fb0", "ffe27a", "5ec8d8")): F = frente((t - n * .09) / .72, n); L = 9 * W / 1080; o = _mez(o, hexa("23102f"), rampa(F + L - y, -1, 1)); o = _mez(o, hexa(c), rampa(F - y, -1, 1))
    F = frente((t - .28) / .72, 9); o = _mez(o, hexa("23102f"), rampa(F + 14 * W / 1080 - y, -1, 1)); return _mez(o, B, rampa(F - y, -1, 1))
def triangulos(A, B, t, i):
    H, W = A.shape[:2]; n = 6; ny = max(3, round(n * H / W)); q = np.random.default_rng(8); X, Y = np.meshgrid(np.linspace(-20, W + 20, n + 1), np.linspace(-20, H + 20, ny + 1)); X[:, 1:-1] += q.uniform(-.3, .3, X[:, 1:-1].shape) * W / n; Y[1:-1] += q.uniform(-.3, .3, Y[1:-1].shape) * H / ny
    base = Image.fromarray((A * 255).astype(np.uint8)); o = Image.fromarray((B * 255).astype(np.uint8)); R = math.hypot(W, H) / 2
    for r in range(ny):
        for c in range(n):
            a, b, d, e = [(X[r + p, c + s], Y[r + p, c + s]) for p, s in ((0, 0), (0, 1), (1, 1), (1, 0))]
            for tri in ((a, b, d), (a, d, e)) if (r + c) % 2 else ((a, b, e), (b, d, e)):
                z = q.random(); m = np.mean(tri, 0); dist = math.hypot(m[0] - W / 2, m[1] - H / 2) / R; s0 = .16 + dist * .34 + z * .12; k = max(0, min(1, (t - s0) / .38)) ** 2
                if k >= 1: continue
                es = (1 - .03 * _sal(t, 0, .15)) * (1 - k); an = math.atan2(m[1] - H / 2, m[0] - W / 2); dx, dy = math.cos(an) * W * .4 * k, math.sin(an) * H * .22 * k + H * .16 * k * k; gi = (z - .5) * 4 * k; pts = [(m[0] + dx + ((p[0] - m[0]) * math.cos(gi) - (p[1] - m[1]) * math.sin(gi)) * es, m[1] + dy + ((p[0] - m[0]) * math.sin(gi) + (p[1] - m[1]) * math.cos(gi)) * es) for p in tri]
                x0, y0, x1, y1 = [int(v) for v in (max(0, min(p[0] for p in pts)), max(0, min(p[1] for p in pts)), min(W, max(p[0] for p in pts) + 1), min(H, max(p[1] for p in pts) + 1))]
                if x1 <= x0 or y1 <= y0: continue
                inv = 1 / max(es, .02); co, si = math.cos(-gi) * inv, math.sin(-gi) * inv; ox, oy = m[0] + dx, m[1] + dy; mk = Image.new("L", (x1 - x0, y1 - y0)); ImageDraw.Draw(mk).polygon([(p[0] - x0, p[1] - y0) for p in pts], fill=255)
                tr = base.transform((x1 - x0, y1 - y0), Image.AFFINE, (co, -si, m[0] + co * (x0 - ox) - si * (y0 - oy), si, co, m[1] + si * (x0 - ox) + co * (y0 - oy)), Image.BILINEAR); br = abs(z - .5) * .5 * _sal(t, 0, .15); tr = Image.blend(tr, Image.new("RGB", tr.size, (255, 255, 255) if z > .5 else (47, 85, 112)), br); o.paste(tr, (x0, y0), mk)
    return np.asarray(o, F32) / 255
def pincel(A, B, t, i):
    H, W = A.shape[:2]; n = max(4, round(H / W * 5)); P = [(-.25 * W if k % 2 == 0 else 1.25 * W, H * (1.02 - k * 1.06 / n)) for k in range(n + 1)]; gr = H / n * 1.75
    def trazo(f, ancho):
        im, d = _m(W // 4, H // 4); f = max(0, min(1, f)) * n
        for k in range(n):
            q = min(1, f - k)
            if q <= 0: break
            p0, p1 = P[k], P[k + 1]; e = (p0[0] + (p1[0] - p0[0]) * q, p0[1] + (p1[1] - p0[1]) * q); d.line([(p0[0] / 4, p0[1] / 4), (e[0] / 4, e[1] / 4)], fill=255, width=int(ancho / 4)); rr = ancho / 8
            for z in (p0, e): d.ellipse([z[0] / 4 - rr, z[1] / 4 - rr, z[0] / 4 + rr, z[1] / 4 + rr], fill=255)
        m = tam(np.asarray(im, F32) / 255, W, H); m = g(m, 7 * W / 1080); cer = np.asarray(Image.fromarray(np.random.default_rng(6).standard_normal((H // 5, W // 60 + 2)).astype(F32), "F").resize((W, H), Image.BICUBIC)); return rampa(m + cer * .20, .46, .54)
    o = _mez(A, hexa("1f6f9e"), trazo(t / .9, gr)); o = _mez(o, hexa("fbf3df"), trazo((t - .05) / .9, gr * 1.02)); return _mez(o, B, np.maximum(trazo((t - .10) / .88, gr * (1 + .5 * _sal(t, .7, 1))), _sal(t, .9, 1)))
def ladrillos(A, B, t, i):
    H, W = A.shape[:2]; an = W / 5; al = an * .56; nf = math.ceil(H / al); q = np.random.default_rng(2); o = Image.fromarray((A * 255).astype(np.uint8)); ent = Image.fromarray((B * 255).astype(np.uint8)); cols = ["c8201c", "ffcf1f", "1f6fc4", "2f9e44", "f4f4f0"]
    for r in range(nf):
        for c in range(6 if r % 2 else 5):
            x, y = c * an - (an / 2 if r % 2 else 0), H - (r + 1) * al; z, col = q.random(), cols[q.integers(0, 5)]; t0 = r / nf * .50 + z * .08; k = (t - t0) / .22
            if k <= 0: continue
            k = min(1, k) ** 2; yy = y - (1 - k) * (y + al * 2.5); rgb = tuple(int(v * 255) for v in hexa(col)); pi = _sal(t, t0 + .22, t0 + .34); w, h = int(an + 1), int(al + 1); im = Image.new("RGB", (w, h), rgb); d = ImageDraw.Draw(im); cl = tuple(min(255, int(v * 1.0 + 50)) for v in rgb); os_ = tuple(int(v * .7) for v in rgb); e = max(2, int(al * .07)); d.rectangle([0, 0, w, e], fill=cl); d.rectangle([0, h - e, w, h], fill=os_); d.rectangle([w - e, 0, w, h], fill=os_)
            if pi < 1:
                dd = ImageDraw.Draw(o)
                for s in range(3): sx = x + an * (.08 + s * .30); dd.rounded_rectangle([sx, yy - al * .16, sx + an * .24, yy + 2], int(al * .05), fill=rgb); dd.rectangle([sx + 2, yy - al * .13, sx + an * .24 - 2, yy - al * .09], fill=cl)
            if pi > 0: im = Image.blend(im, ent.crop((int(x), int(yy), int(x) + w, int(yy) + h)), pi)
            o.paste(im, (int(x), int(yy)))
    return np.asarray(o, F32) / 255
ENTRA = {"plastilina": circulos, "anime": katana, "pixel": pixela, "vector": circulos, "comic": explosion, "3d": escaner, "dibujo": pintura, "lowpoly": triangulos, "acuarela": pincel, "bloques": ladrillos, "original": katana}
ANTES, DESPUES = .30, .40                                                       # segundos de transición antes y después del cambio

# ---------------------------------------------------------------- trabajo de cada proceso
def _listo(datos): _P.update(preparar(datos))
def preparar(d):
    """paletas sacadas del video entero, para que los colores no salten de un cuadro a otro"""
    m = d["muestras"].reshape(-1, 3); l = lum(m); P = dict(lo=float(np.percentile(l, 1)), hi=float(np.percentile(l, 99)), hdr=d["hdr"]); m = np.clip((m - P["lo"]) / max(.2, P["hi"] - P["lo"]), 0, 1); P["viv"] = float(np.clip(1 - (np.mean(m.max(-1) - m.min(-1)) - .10) / .16, .12, 1)); _P["viv"] = P["viv"]; P["gam"] = float(np.clip(math.log(.33) / math.log(np.clip(np.median(lum(m)), .02, .9)), .70, 1.1)); m = m ** P["gam"]
    def km(x, k):
        cr = x.max(-1) - x.min(-1); p = .08 + np.clip(cr, 0, 1.2) ** 1.5; x = x[np.random.default_rng(1).choice(len(x), 14000, p=p / p.sum())]; c, _ = kmeans2(x.astype(np.float64), k, iter=25, minit="++", seed=1); return np.nan_to_num(c).astype(F32)
    ino = lambda x: np.clip(lum(x)[..., None] + (x - lum(x)[..., None]) / 2.2, 0, 1); cs = (lambda s: color_estilo(m, s)) if d["color"] else (lambda s: m); P["color"] = d["color"]; P["pal9"], P["pal14"], P["paldib"] = ino(km(croma(cs("vector")), 13)), ino(km(croma(m), 16)), ino(km(croma(cs("dibujo")), 16)); P["plano9"] = satura(np.clip((P["pal9"] - .5) * 1.06 + .55, 0, 1), 1.9); v, r = hexa("2a1a6e"), hexa("ff5fb0")
    def neon(x): L = np.clip(lum(x), 0, 1)[..., None]; x = satura(np.clip(x, 0, 1), 1.7); return np.clip(x * (.62 + .45 * L) + v * .42 * (1 - L) ** 1.5 + r * .10 * np.sin(np.pi * L), 0, 1)
    P["neon"] = neon; P["palneon"] = np.concatenate([km(neon(cs("pixel")), 22), np.stack([hexa("130f30"), hexa("5ff0ff"), hexa("ff4fa3"), hexa("fff3c4")])]); return P
def a_sdr(x, tipo):
    """los iPhone graban en HDR; sin esto los colores salen lavados"""
    v = np.arange(256, dtype=np.float64) / 255
    if tipo == "hlg": a_, b_, c_ = .17883277, .28466892, .55991073; e = np.where(v <= .5, v * v / 3, (np.exp((v - c_) / a_) + b_) / 12) * 3.77
    else: p = np.clip(v, 1e-6, 1) ** (1 / 78.84375); e = (np.clip(p - .8359375, 0, None) / (18.8515625 - 18.6875 * p)) ** (1 / .1593017578125) * 10000 / 203
    z = e.astype(F32)[x]; z = z @ np.array([[1.6605, -.1246, -.0182], [-.5876, 1.1329, -.1006], [-.0728, -.0083, 1.1187]], F32); z = np.clip(z, 0, None); z = z * (1 + z / 9) / (1 + z * .55); return np.clip(z * 1.32, 0, 1) ** (1 / 2.2)
def entrada(x): return x.astype(F32) / 255 if not _P.get("hdr") else a_sdr(x, _P["hdr"])
def estilo(x, s, i):
    a = entrada(x)
    if s == "original": return a
    lo, hi = _P["lo"], max(_P["lo"] + .2, _P["hi"]); n = np.clip((a - lo) / (hi - lo), 0, 1); n = (n ** _P["gam"]).astype(F32); return HACER[s](color_estilo(n, s) if _P["color"] else n, i, _P)
def tarea(t):
    if t[0] == "e": _, x, s, i = t; o = estilo(x, s, i)
    else:
        _, xa, sa, ia, xb, sb, ib, k, i = t; A, B = estilo(xa, sa, ia), estilo(xb, sb, ib); f = ENTRA[sb]; o = f(A, B, k, i, estilo(xb, "3d", ib) if sb != "3d" else np.clip(estilo(xb, "3d", ib) * 1.25, 0, 1)) if f is escaner else f(A, B, k, i)
    return (np.clip(o, 0, 1) * 255 + .5).astype(np.uint8)

# ---------------------------------------------------------------- video
def ffmpeg():
    e = shutil.which("ffmpeg")
    if e: return e
    try: import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError: sys.exit("Falta ffmpeg. Corré el efecto con scripts/animar.sh, que lo instala solo")
def letra(n):
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(f): return ImageFont.truetype(f, n)
    return ImageFont.load_default(n)
def ficha(ff, v):
    t = subprocess.run([ff, "-hide_banner", "-i", v], capture_output=True, text=True, errors="ignore").stderr; vi = next((l for l in t.splitlines() if "Video:" in l), None)
    if not vi: sys.exit(f"No pude abrir {v} como video.")
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t); dur = int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]) if d else 0; q = re.search(r"([\d.]+) fps", vi) or re.search(r"([\d.]+) tbr", vi); fps = float(q[1]) if q else 30
    im = Image.open(io.BytesIO(subprocess.run([ff, "-v", "error", "-i", v, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-"], capture_output=True).stdout)); return dict(dur=dur, fps=fps, w=im.width, h=im.height, audio="Audio:" in t, hdr="hlg" if "arib-std-b67" in vi else "pq" if "smpte2084" in vi else None)
def cuadros(ff, v, W, H, fps, desde, dura, extra=""):
    c = [ff, "-v", "error", "-ss", f"{desde:.3f}", "-i", v] + (["-t", f"{dura:.3f}"] if dura else []) + ["-an", "-vf", f"fps={fps:g},{extra}scale={W}:{H}:flags=area,setsar=1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]; p = subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL); n = W * H * 3
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n: break
            yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    finally: p.stdout.close(); p.kill(); p.wait()
def leer_plan(txt):
    L = []
    for p in re.split(r"[\s,]+", txt.strip()):
        m = re.fullmatch(r"([\d.]+)(?::([\d.]+))?[:=]([^\d\W][\w-]*|3d)", p.lower())
        if not m: sys.exit(f'No entendí "{p}" en el plan. Ejemplo: --plan "0:original 2:comic 5:pixel"')
        L.append((float(m[1]) * (60 if m[2] else 1) + float(m[2] or 0), nombre(m[3])))
    L.sort(); return L if L[0][0] <= 0 else [(0.0, "original")] + L
def nombre(s):
    s = s.lower().replace(" ", ""); s = ALIAS.get(s, s)
    if s not in ESTILOS + ["original"]: sys.exit(f'No existe el estilo "{s}". Hay: {", ".join(ESTILOS)}')
    return s
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument
    A("video"); A("--estilo"); A("--plan"); A("--todos", action="store_true"); A("--cada", type=float, default=2.0, help="segundos por estilo con --todos"); A("--arranque", type=float, default=0, help="segundos sin efecto antes del primer estilo, con --todos"); A("--muestra", action="store_true"); A("--mirar", action="store_true", help="hoja con 12 cuadros del video, para revisar un resultado"); A("--en", type=float, help="segundo que se usa para la muestra")
    A("--desde", type=float, default=0); A("--hasta", type=float); A("--salida"); A("--colores", choices=["estilo", "video"], default="estilo", help="estilo: cada animación trae su paleta; video: respeta los colores filmados"); A("--lado", type=int, default=1080, help="lado corto máximo en píxeles"); A("--fps", type=float); A("--nucleos", type=int, default=max(1, (os.cpu_count() or 4) - 3)); o = ap.parse_args()
    if not os.path.isfile(o.video): sys.exit(f"No encuentro el video: {o.video}")
    ff = ffmpeg(); V = ficha(ff, o.video); k = min(1, o.lado / min(V["w"], V["h"])); W, H = (int(V["w"] * k) // 4 * 4, int(V["h"] * k) // 4 * 4); base = os.path.splitext(o.video)[0]; fin = min(o.hasta or V["dur"], V["dur"] or 1e9); dura = fin - o.desde
    try: os.nice(10)
    except OSError: pass
    ms = [x for t in np.linspace(.04, .96, 10) for x in cuadros(ff, o.video, 48, 48, 30, o.desde + dura * t, .04)]; ms = np.stack(ms); ms = ms.astype(F32) / 255 if not V["hdr"] else a_sdr(ms, V["hdr"]); datos = dict(muestras=ms, hdr=V["hdr"], color=o.colores == "estilo")
    if o.mirar:
        w = 260 if H > W else 460; h = int(w * H / W); col = 6 if H > W else 4; hoja = Image.new("RGB", (col * (w + 8) + 8, math.ceil(12 / col) * (h + 40) + 8), (18, 18, 20)); d = ImageDraw.Draw(hoja)
        for n, t in enumerate(np.linspace(o.desde, max(o.desde, fin - .15), 12)):
            for x in cuadros(ff, o.video, w, h, 30, t, .05): hoja.paste(Image.fromarray(x), (8 + n % col * (w + 8), 8 + n // col * (h + 40))); d.text((12 + n % col * (w + 8), 12 + h + n // col * (h + 40)), f"{t:.1f} s", fill="white", font=letra(20)); break
        s = o.salida or base + "-revision.jpg"; hoja.save(s, quality=90); print("Hoja lista:", s); return
    if o.muestra:
        x = next(cuadros(ff, o.video, W, H, 30, o.en if o.en is not None else o.desde + dura / 2, .1)); L = ["original"] + ESTILOS; col = 6 if H > W else 4; w = 330 if H > W else 480; h = int(w * H / W); hoja = Image.new("RGB", (col * (w + 10) + 10, math.ceil(len(L) / col) * (h + 54) + 10), (18, 18, 20)); d = ImageDraw.Draw(hoja)
        with ProcessPoolExecutor(o.nucleos, initializer=_listo, initargs=(datos,)) as ex:
            for n, im in enumerate(ex.map(tarea, [("e", x, s, 0) for s in L])): px, py = 10 + n % col * (w + 10), 10 + n // col * (h + 54); hoja.paste(Image.fromarray(im).resize((w, h), Image.LANCZOS), (px, py)); d.text((px + 4, py + h + 8), f'{n}. {NOMBRES[L[n]]}' if n else "Original", fill="white", font=letra(28))
        s = o.salida or base + "-muestra.jpg"; hoja.save(s, quality=92); print("Muestra lista:", s); return
    if o.todos: plan = ([(0.0, "original")] if o.arranque else []) + [(o.arranque + n * o.cada, s) for n, s in enumerate(ESTILOS)]; dura = min(dura, o.arranque + o.cada * 10)
    elif o.plan: plan = leer_plan(o.plan)
    elif o.estilo: plan = [(0.0, nombre(o.estilo))]
    else: ap.error("decime qué hacer: --muestra, --estilo, --plan, --todos o --mirar")
    plan = [p for p in plan if p[0] < dura]; fps = o.fps or min(60, V["fps"]); T = [p[0] for p in plan]; S = [p[1] for p in plan]; N = max(1, int(round(dura * fps))); sal = o.salida or f'{base}-{S[0] if len(S) == 1 else "animado"}.mp4'
    if os.path.abspath(sal) == os.path.abspath(o.video): sys.exit("La salida no puede pisar el video original.")
    paso = {s: max(1, round(fps / RITMO.get(s, fps))) for s in ESTILOS + ["original"]}
    enc = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:g}", "-i", "-", "-ss", f"{o.desde:.3f}", "-t", f"{dura:.3f}", "-i", o.video, "-map", "0:v"] + (["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"] if V["audio"] else []) + ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", "-map_metadata", "-1", sal], stdin=subprocess.PIPE)
    t0 = time.time(); cola = deque(); hechos = 0; ult = [None, None]; guard = OrderedDict()
    def saca():
        nonlocal hechos
        r = cola.popleft().result(); enc.stdin.write(r.tobytes()); hechos += 1
        if hechos % max(1, N // 10) == 0: print(f"{100 * hechos // N}%  ({time.time() - t0:.0f} s)", flush=True)
    with ProcessPoolExecutor(o.nucleos, initializer=_listo, initargs=(datos,)) as ex:
        for i, x in enumerate(cuadros(ff, o.video, W, H, fps, o.desde, dura, "" if S == ["original"] else "hqdn3d=2:2:5:5,")):
            if i >= N: break
            guard[i] = x
            while len(guard) > max(paso.values()) + 1: guard.popitem(last=False)
            t = i / fps; n = max(q for q in range(len(T)) if T[q] <= t or q == 0); e = lambda q: i - i % paso[S[q]]; e2 = lambda q: guard.get(e(q), x)
            m = n if n and t < T[n] + DESPUES else n + 1 if n + 1 < len(T) and t >= T[n + 1] - ANTES else None
            if m is not None and S[m] != S[m - 1]: cl, tr = None, ("t", e2(m - 1), S[m - 1], e(m - 1), e2(m), S[m], e(m), (t - T[m] + ANTES) / (ANTES + DESPUES), i)
            else: cl, tr = (e(n), S[n]), ("e", e2(n), S[n], e(n))
            if cl is None or ult[0] != cl: ult = [cl, ex.submit(tarea, tr)]
            cola.append(ult[1])
            while len(cola) > o.nucleos * 3: saca()
        while cola: saca()
    enc.stdin.close()
    if enc.wait(): sys.exit("ffmpeg no pudo guardar el video.")
    print(f"Listo en {time.time() - t0:.0f} s: {sal}  ({W}x{H}, {fps:g} fps, {hechos / fps:.1f} s)")
if __name__ == "__main__": main()
