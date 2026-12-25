"""Official Janome / Elna thread palette and Elna eXpressive 830 hoop specifications."""

from __future__ import annotations

import math
from typing import Any

# Elna / Janome standard hoop specifications (dimensions in mm)
# jpx_hoop_code values match native Wilcom / Janome / Elna .JPX header field 0x28:
#   14 (0x0E): <= 100x90 mm (FA10 / small square)
#   24 (0x18): <= 110x110 mm (Hoop A / F)
#   12 (0x0C): <= 126x110 mm (Hoop B horizontal)
#   25 (0x19): <= 140x140 mm (SQ14b)
#    6 (0x06): <= 140x200 mm (RE20b)
#   65535 (0xFFFF): > 140x200 mm (SQ20b 200x200, RE28b 200x280, custom/large)
ELNA_830_HOOPS: dict[str, dict[str, Any]] = {
    "50x50": {
        "id": "50x50",
        "name": "50 × 50 mm — Bastidor C / FA5 (Monogramas y Brazo Libre)",
        "width_mm": 50.0,
        "height_mm": 50.0,
        "jef_hoop_code": 1,
        "jpx_hoop_code": 14,
        "group": "Pequeños / Brazo Libre",
    },
    "100x40": {
        "id": "100x40",
        "name": "100 × 40 mm — Bastidor RE10b / FA10 (Mangas y Puños - Horiz.)",
        "width_mm": 100.0,
        "height_mm": 40.0,
        "jef_hoop_code": 1,
        "jpx_hoop_code": 14,
        "group": "Pequeños / Brazo Libre",
    },
    "40x100": {
        "id": "40x100",
        "name": "40 × 100 mm — Bastidor RE10b / FA10 (Mangas y Puños - Vert.)",
        "width_mm": 40.0,
        "height_mm": 100.0,
        "jef_hoop_code": 1,
        "jpx_hoop_code": 24,
        "group": "Pequeños / Brazo Libre",
    },
    "100x100": {
        "id": "100x100",
        "name": "100 × 100 mm — Bastidor Cuadrado (100 × 100)",
        "width_mm": 100.0,
        "height_mm": 100.0,
        "jef_hoop_code": 0,
        "jpx_hoop_code": 24,
        "group": "Medianos / Estándar",
    },
    "110x110": {
        "id": "110x110",
        "name": "110 × 110 mm — Bastidor A / F Estándar (110 × 110)",
        "width_mm": 110.0,
        "height_mm": 110.0,
        "jef_hoop_code": 0,
        "jpx_hoop_code": 24,
        "group": "Medianos / Estándar",
    },
    "126x110": {
        "id": "126x110",
        "name": "126 × 110 mm — Bastidor B Mediano (Horizontal)",
        "width_mm": 126.0,
        "height_mm": 110.0,
        "jef_hoop_code": 3,
        "jpx_hoop_code": 12,
        "group": "Medianos / Estándar",
    },
    "110x126": {
        "id": "110x126",
        "name": "110 × 126 mm — Bastidor B Mediano (Vertical)",
        "width_mm": 110.0,
        "height_mm": 126.0,
        "jef_hoop_code": 3,
        "jpx_hoop_code": 25,
        "group": "Medianos / Estándar",
    },
    "140x140": {
        "id": "140x140",
        "name": "140 × 140 mm — Bastidor SQ14b (Cuadrado Mediano)",
        "width_mm": 140.0,
        "height_mm": 140.0,
        "jef_hoop_code": 2,
        "jpx_hoop_code": 25,
        "group": "Medianos / Estándar",
    },
    "140x200": {
        "id": "140x200",
        "name": "140 × 200 mm — Bastidor RE20b / A Grande (Vertical)",
        "width_mm": 140.0,
        "height_mm": 200.0,
        "jef_hoop_code": 2,
        "jpx_hoop_code": 6,
        "group": "Grandes / Extra Grandes",
    },
    "200x140": {
        "id": "200x140",
        "name": "200 × 140 mm — Bastidor RE20b / A Grande (Horizontal)",
        "width_mm": 200.0,
        "height_mm": 140.0,
        "jef_hoop_code": 2,
        "jpx_hoop_code": 65535,
        "group": "Grandes / Extra Grandes",
    },
    "170x200": {
        "id": "170x200",
        "name": "170 × 200 mm — Bastidor RE20a (Vertical)",
        "width_mm": 170.0,
        "height_mm": 200.0,
        "jef_hoop_code": 4,
        "jpx_hoop_code": 65535,
        "group": "Grandes / Extra Grandes",
    },
    "200x170": {
        "id": "200x170",
        "name": "200 × 170 mm — Bastidor RE20a (Horizontal)",
        "width_mm": 200.0,
        "height_mm": 170.0,
        "jef_hoop_code": 4,
        "jpx_hoop_code": 65535,
        "group": "Grandes / Extra Grandes",
    },
    "200x200": {
        "id": "200x200",
        "name": "200 × 200 mm — Bastidor SQ20b (Cuadrado Grande)",
        "width_mm": 200.0,
        "height_mm": 200.0,
        "jef_hoop_code": 4,
        "jpx_hoop_code": 65535,
        "group": "Grandes / Extra Grandes",
    },
    "200x280": {
        "id": "200x280",
        "name": "200 × 280 mm — Bastidor RE28b (Extra Grande - Vertical)",
        "width_mm": 200.0,
        "height_mm": 280.0,
        "jef_hoop_code": 4,
        "jpx_hoop_code": 65535,
        "group": "Grandes / Extra Grandes",
    },
    "280x200": {
        "id": "280x200",
        "name": "280 × 200 mm — Bastidor RE28b (Extra Grande - Horizontal)",
        "width_mm": 280.0,
        "height_mm": 200.0,
        "jef_hoop_code": 4,
        "jpx_hoop_code": 65535,
        "group": "Grandes / Extra Grandes",
    },
    "230x300": {
        "id": "230x300",
        "name": "230 × 300 mm — Bastidor GR / Giga (230 × 300)",
        "width_mm": 230.0,
        "height_mm": 300.0,
        "jef_hoop_code": 4,
        "jpx_hoop_code": 65535,
        "group": "Grandes / Extra Grandes",
    },
}


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


# Exact 78 official Janome / Elna JEF palette threads (matching JEF index 1..78)
_RAW_JANOME_PALETTE: list[tuple[int, str, str, tuple[int, int, int]]] = [
    (1, "002", "Negro (Black)", (0, 0, 0)),
    (2, "001", "Blanco (White)", (255, 255, 255)),
    (3, "204", "Amarillo (Yellow)", (255, 255, 23)),
    (4, "203", "Naranja (Orange)", (255, 102, 0)),
    (5, "219", "Verde Oliva (Olive Green)", (47, 89, 51)),
    (6, "226", "Verde (Green)", (35, 115, 54)),
    (7, "217", "Azul Cielo (Sky)", (101, 194, 200)),
    (8, "208", "Púrpura (Purple)", (171, 90, 150)),
    (9, "201", "Rosa (Pink)", (246, 105, 160)),
    (10, "225", "Rojo (Red)", (255, 0, 0)),
    (11, "214", "Marrón (Brown)", (177, 112, 78)),
    (12, "207", "Azul (Blue)", (11, 47, 132)),
    (13, "003", "Oro (Gold)", (228, 195, 93)),
    (14, "205", "Marrón Oscuro (Dark Brown)", (72, 26, 5)),
    (15, "209", "Violeta Pálido (Pale Violet)", (172, 156, 199)),
    (16, "210", "Amarillo Pálido (Pale Yellow)", (252, 242, 148)),
    (17, "211", "Rosa Pálido (Pale Pink)", (249, 153, 183)),
    (18, "212", "Melocotón (Peach)", (250, 179, 129)),
    (19, "213", "Beige (Beige)", (201, 164, 128)),
    (20, "215", "Rojo Vino (Wine Red)", (151, 5, 51)),
    (21, "216", "Cielo Pálido (Pale Sky)", (160, 184, 204)),
    (22, "218", "Verde Amarillo (Yellow Green)", (127, 194, 28)),
    (23, "220", "Gris Plata (Silver Gray)", (229, 229, 229)),
    (24, "221", "Gris (Gray)", (136, 155, 155)),
    (25, "227", "Aguamarina Pálido (Pale Aqua)", (152, 214, 189)),
    (26, "228", "Azul Bebé (Baby Blue)", (178, 225, 227)),
    (27, "229", "Azul Polvo (Powder Blue)", (54, 139, 160)),
    (28, "230", "Azul Brillante (Bright Blue)", (79, 131, 171)),
    (29, "231", "Azul Pizarra (Slate Blue)", (56, 106, 145)),
    (30, "232", "Azul Marino (Navy Blue)", (7, 22, 80)),
    (31, "233", "Rosa Salmón (Salmon Pink)", (249, 153, 162)),
    (32, "234", "Coral (Coral)", (249, 103, 107)),
    (33, "235", "Naranja Tostado (Burnt Orange)", (227, 49, 31)),
    (34, "236", "Canela (Cinnamon)", (226, 161, 136)),
    (35, "237", "Sombra (Umber)", (181, 148, 116)),
    (36, "238", "Rubio (Blond)", (228, 207, 153)),
    (37, "239", "Girasol (Sunflower)", (255, 203, 0)),
    (38, "240", "Rosa Orquídea (Orchid Pink)", (225, 173, 212)),
    (39, "241", "Púrpura Peonía (Peony Purple)", (195, 0, 126)),
    (40, "242", "Burdeos (Burgundy)", (128, 0, 75)),
    (41, "243", "Púrpura Real (Royal Purple)", (84, 5, 113)),
    (42, "244", "Rojo Cardenal (Cardinal Red)", (177, 5, 37)),
    (43, "245", "Verde Ópalo (Opal Green)", (202, 224, 192)),
    (44, "246", "Verde Musgo (Moss Green)", (137, 152, 86)),
    (45, "247", "Verde Prado (Meadow Green)", (92, 148, 26)),
    (46, "248", "Verde Oscuro (Dark Green)", (0, 49, 20)),
    (47, "249", "Aguamarina (Aquamarine)", (93, 174, 148)),
    (48, "250", "Verde Esmeralda (Emerald Green)", (76, 191, 143)),
    (49, "251", "Verde Pavo Real (Peacock Green)", (0, 119, 114)),
    (50, "252", "Gris Oscuro (Dark Gray)", (89, 91, 97)),
    (51, "253", "Blanco Marfil (Ivory White)", (255, 255, 242)),
    (52, "254", "Avellana (Hazel)", (177, 88, 24)),
    (53, "255", "Tostado (Toast)", (203, 138, 7)),
    (54, "256", "Salmón (Salmon)", (152, 108, 128)),
    (55, "257", "Marrón Cacao (Cocoa Brown)", (152, 105, 45)),
    (56, "258", "Siena (Sienna)", (77, 52, 25)),
    (57, "259", "Sepia (Sepia)", (76, 51, 11)),
    (58, "260", "Sepia Oscuro (Dark Sepia)", (51, 32, 10)),
    (59, "261", "Azul Violeta (Violet Blue)", (82, 58, 151)),
    (60, "262", "Azul Tinta (Blue Ink)", (13, 33, 126)),
    (61, "263", "Azul Sola (Sola Blue)", (30, 119, 172)),
    (62, "264", "Verde Polvo (Green Dust)", (178, 221, 83)),
    (63, "265", "Carmesí (Crimson)", (243, 54, 137)),
    (64, "266", "Rosa Floral (Floral Pink)", (222, 100, 158)),
    (65, "267", "Vino (Wine)", (152, 65, 97)),
    (66, "268", "Oliva Pardo (Olive Drab)", (76, 86, 18)),
    (67, "269", "Pradera (Meadow)", (76, 136, 31)),
    (68, "270", "Mostaza (Mustard)", (228, 222, 121)),
    (69, "271", "Ocre Amarillo (Yellow Ocher)", (203, 138, 26)),
    (70, "272", "Oro Viejo (Old Gold)", (203, 162, 28)),
    (71, "273", "Melón (Honey Dew)", (255, 152, 5)),
    (72, "274", "Mandarina (Tangerine)", (252, 178, 87)),
    (73, "275", "Amarillo Canario (Canary Yellow)", (255, 229, 5)),
    (74, "202", "Bermellón (Vermilion)", (240, 51, 31)),
    (75, "206", "Verde Brillante (Bright Green)", (26, 132, 45)),
    (76, "222", "Azul Océano (Ocean Blue)", (56, 108, 174)),
    (77, "223", "Gris Beige (Beige Gray)", (227, 196, 180)),
    (78, "224", "Bambú (Bamboo)", (227, 172, 129)),
]

JANOME_ELNA_PALETTE: list[dict[str, Any]] = [
    {
        "jef_index": jef_idx,
        "code": code,
        "name": name,
        "rgb": rgb,
        "hex": _rgb_to_hex(rgb),
        "brand": "Janome/Elna",
    }
    for jef_idx, code, name, rgb in _RAW_JANOME_PALETTE
]


def _rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert sRGB (0..255) to CIELAB (D65 illuminant)."""
    def _lin(c: float) -> float:
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = _lin(rgb[0]), _lin(rgb[1]), _lin(rgb[2])
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_lab = 200.0 * (fy - fz)
    return (L, a, b_lab)


def _ciede2000_distance(lab1: tuple[float, float, float], lab2: tuple[float, float, float]) -> float:
    """Compute perceptual Delta-E (CIEDE2000) between two CIELAB colors."""
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = math.hypot(a1_p, b1)
    C2_p = math.hypot(a2_p, b2)

    def _hp(b_val: float, a_p: float) -> float:
        if b_val == 0.0 and a_p == 0.0:
            return 0.0
        deg = math.degrees(math.atan2(b_val, a_p))
        return deg + 360.0 if deg < 0.0 else deg

    h1_p = _hp(b1, a1_p)
    h2_p = _hp(b2, a2_p)

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    if C1_p * C2_p == 0.0:
        dh_p = 0.0
    else:
        diff = h2_p - h1_p
        if abs(diff) <= 180.0:
            dh_p = diff
        elif diff > 180.0:
            dh_p = diff - 360.0
        else:
            dh_p = diff + 360.0
    dH_p = 2.0 * math.sqrt(C1_p * C2_p) * math.sin(math.radians(dh_p * 0.5))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)
    if C1_p * C2_p == 0.0:
        h_bar_p = h1_p + h2_p
    elif abs(h1_p - h2_p) <= 180.0:
        h_bar_p = 0.5 * (h1_p + h2_p)
    elif (h1_p + h2_p) < 360.0:
        h_bar_p = 0.5 * (h1_p + h2_p + 360.0)
    else:
        h_bar_p = 0.5 * (h1_p + h2_p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar_p - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar_p))
        + 0.32 * math.cos(math.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * math.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    R_C = 2.0 * math.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))
    L_term = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_term) / math.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -math.sin(math.radians(2.0 * d_theta)) * R_C

    return math.sqrt(
        (dL_p / S_L) ** 2
        + (dC_p / S_C) ** 2
        + (dH_p / S_H) ** 2
        + R_T * (dC_p / S_C) * (dH_p / S_H)
    )


_PALETTE_LAB: list[tuple[float, float, float]] = [
    _rgb_to_lab(entry["rgb"]) for entry in JANOME_ELNA_PALETTE
]


def match_nearest_janome_thread(rgb: tuple[int, int, int]) -> dict[str, Any]:
    """Return the closest official Janome/Elna thread for a given (R, G, B) tuple using CIEDE2000."""
    r = max(0, min(255, int(round(rgb[0]))))
    g = max(0, min(255, int(round(rgb[1]))))
    b = max(0, min(255, int(round(rgb[2]))))
    target = (r, g, b)
    target_lab = _rgb_to_lab(target)

    best_entry = JANOME_ELNA_PALETTE[0]
    best_dist = float("inf")
    for entry, entry_lab in zip(JANOME_ELNA_PALETTE, _PALETTE_LAB):
        dist = _ciede2000_distance(target_lab, entry_lab)
        if dist < best_dist:
            best_dist = dist
            best_entry = entry

    return {
        "jef_index": best_entry["jef_index"],
        "code": best_entry["code"],
        "name": best_entry["name"],
        "rgb": list(best_entry["rgb"]),
        "hex": best_entry["hex"],
        "brand": best_entry["brand"],
        "original_rgb": [r, g, b],
        "original_hex": _rgb_to_hex(target),
        "distance": round(best_dist, 2),
    }


def get_hoop_spec(hoop_id: str) -> dict[str, Any]:
    """Return Elna eXpressive 830 hoop specification by ID, defaulting to 140x200 if unknown."""
    return ELNA_830_HOOPS.get(hoop_id, ELNA_830_HOOPS["140x200"])
