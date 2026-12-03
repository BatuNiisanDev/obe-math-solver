import re
import copy
from fractions import Fraction

import streamlit as st

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="SPL Solver (OBE)", layout="centered")
st.title("🧮 Matriks & SPL Solver (OBE)")
st.write(
    "Menyelesaikan Sistem Persamaan Linear menggunakan **Eliminasi Gauss-Jordan** "
    "dengan perhitungan pecahan eksak."
)

DEFAULT_VARS = ["x", "y", "z", "w", "v", "u"]
PARAM_POOL = ["t", "s", "r", "p", "q", "k", "m", "n"]


# --- FUNGSI BANTU FORMAT ---
def format_pecahan(val: Fraction) -> str:
    """Mengubah objek Fraction menjadi string yang rapi."""
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def render_matriks_latex(matrix, n_vars):
    """Menampilkan matriks augmented dalam format LaTeX."""
    rows_str = []
    for row in matrix:
        kiri = " & ".join(format_pecahan(x) for x in row[:-1])
        kanan = format_pecahan(row[-1])
        rows_str.append(f"{kiri} & {kanan}")

    col_format = "c" * n_vars + "|c"
    body = " \\\\ ".join(rows_str)
    return f"\\left[\\begin{{array}}{{{col_format}}} {body} \\end{{array}}\\right]"


# --- PARSER INPUT ---
def parse_koefisien_sel(teks: str, var: str) -> Fraction:
    """
    Mengubah isi sel menjadi koefisien.
    Menerima: '2', '-3/4', '0.5', 'x' (=1), '-x' (=-1), '2x', '1/2x', '(1/2)x'.
    """
    s = teks.strip().lower().replace(" ", "").replace("*", "")
    s = s.replace("(", "").replace(")", "")
    if s == "":
        return Fraction(0)
    s = s.replace(var.lower(), "")
    if s in ("", "+"):
        return Fraction(1)
    if s == "-":
        return Fraction(-1)
    return Fraction(s)


def parse_nilai(teks: str) -> Fraction:
    """Parsing sel hasil (ruas kanan): angka bulat, pecahan, atau desimal."""
    s = teks.strip().replace(" ", "")
    if s == "":
        return Fraction(0)
    return Fraction(s)


TERM_RE = re.compile(r"([+-]?)\s*(\d+(?:\.\d+)?(?:/\d+)?)?\s*\*?\s*([a-zA-Z])?")


def parse_sisi(sisi: str):
    """Parsing satu sisi persamaan -> (dict variabel->koef, konstanta)."""
    sisi = sisi.strip()
    if sisi == "":
        raise ValueError("Ada sisi persamaan yang kosong.")
    if not re.fullmatch(r"[0-9a-zA-Z+\-*/.\s]+", sisi):
        raise ValueError(f"Karakter tidak valid pada: `{sisi}`")

    koef, konstanta = {}, Fraction(0)
    ditemukan = False
    for tanda, angka, var in TERM_RE.findall(sisi):
        if angka == "" and var == "":
            continue
        ditemukan = True
        nilai = Fraction(angka) if angka else Fraction(1)
        if tanda == "-":
            nilai = -nilai
        if var:
            var = var.lower()
            koef[var] = koef.get(var, Fraction(0)) + nilai
        else:
            konstanta += nilai
    if not ditemukan:
        raise ValueError(f"Tidak ada suku yang terbaca pada: `{sisi}`")
    return koef, konstanta


def parse_persamaan(teks_semua: str):
    """
    Parsing banyak persamaan (satu per baris), contoh:
        2x + 3y - z = 5
        x - y + 2z = 1/2
    Mengembalikan (matriks_augmented, daftar_variabel).
    """
    baris = [b.strip() for b in teks_semua.splitlines() if b.strip()]
    if not baris:
        raise ValueError("Belum ada persamaan yang dimasukkan.")

    parsed = []
    urutan_var = []
    for b in baris:
        if b.count("=") != 1:
            raise ValueError(f"Persamaan harus memiliki tepat satu tanda '=': `{b}`")
        kiri, kanan = b.split("=")
        k1, c1 = parse_sisi(kiri)
        k2, c2 = parse_sisi(kanan)
        # Pindahkan semua suku variabel ke kiri, konstanta ke kanan
        total = dict(k1)
        for v, k in k2.items():
            total[v] = total.get(v, Fraction(0)) - k
        rhs = c2 - c1
        for v in list(k1.keys()) + list(k2.keys()):
            if v not in urutan_var:
                urutan_var.append(v)
        parsed.append((total, rhs))

    # Urutkan variabel secara alfabet agar konsisten (x, y, z / a, b, c, ...)
    urutan_var = sorted(urutan_var)
    if not urutan_var:
        raise ValueError("Tidak ditemukan variabel pada persamaan.")

    matriks = []
    for total, rhs in parsed:
        matriks.append([total.get(v, Fraction(0)) for v in urutan_var] + [rhs])
    return matriks, urutan_var


# --- ALGORITMA ELIMINASI GAUSS-JORDAN ---
def solve_gauss_jordan(matrix_input, n_vars, var_names):
    M = copy.deepcopy(matrix_input)
    rows = len(M)
    cols = n_vars + 1
    langkah = [("Matriks Augmented Awal", copy.deepcopy(M))]

    pivot_row = 0
    pivot_cols = []

    for col in range(n_vars):
        if pivot_row >= rows:
            break

        sel_row = None
        for r in range(pivot_row, rows):
            if M[r][col] != 0:
                sel_row = r
                break
        if sel_row is None:
            continue

        if sel_row != pivot_row:
            M[pivot_row], M[sel_row] = M[sel_row], M[pivot_row]
            langkah.append((
                f"Tukar Baris {pivot_row + 1} dengan Baris {sel_row + 1} (karena pivot nol)",
                copy.deepcopy(M),
            ))

        pivot_val = M[pivot_row][col]
        if pivot_val != 1:
            M[pivot_row] = [val / pivot_val for val in M[pivot_row]]
            langkah.append((
                f"Baris {pivot_row + 1} dibagi {format_pecahan(pivot_val)} (membuat pivot = 1)",
                copy.deepcopy(M),
            ))

        for r in range(rows):
            if r != pivot_row and M[r][col] != 0:
                faktor = M[r][col]
                M[r] = [M[r][c] - faktor * M[pivot_row][c] for c in range(cols)]
                tanda = "dikurangi" if faktor > 0 else "ditambah"
                langkah.append((
                    f"Baris {r + 1} {tanda} ({format_pecahan(abs(faktor))} × Baris {pivot_row + 1})",
                    copy.deepcopy(M),
                ))

        pivot_cols.append(col)
        pivot_row += 1

    # Cek inkonsistensi
    for r in range(rows):
        if all(M[r][c] == 0 for c in range(n_vars)) and M[r][-1] != 0:
            return "TIDAK ADA", None, langkah, "Terdapat baris dengan ruas kiri nol tetapi ruas kanan tidak nol (inkonsisten)."

    if len(pivot_cols) == n_vars:
        solusi = [M[i][-1] for i in range(n_vars)]
        return "TUNGGAL", solusi, langkah, "Setiap variabel memiliki pivot utama (solusi unik)."

    # Solusi banyak (parameter)
    param_names = [p for p in PARAM_POOL if p not in var_names]
    free_cols = [c for c in range(n_vars) if c not in pivot_cols]
    param_map = {col: param_names[idx] for idx, col in enumerate(free_cols)}
    ekspresi = {}

    for col, p_name in param_map.items():
        ekspresi[var_names[col]] = p_name

    for r_idx, p_col in enumerate(pivot_cols):
        konstanta = M[r_idx][-1]
        terms = []
        if konstanta != 0:
            terms.append(format_pecahan(konstanta))
        for f_col in free_cols:
            koef = -M[r_idx][f_col]
            if koef == 0:
                continue
            p_name = param_map[f_col]
            if koef == 1:
                terms.append(f"+ {p_name}" if terms else p_name)
            elif koef == -1:
                terms.append(f"- {p_name}")
            elif koef > 0:
                terms.append(f"+ {format_pecahan(koef)}{p_name}" if terms else f"{format_pecahan(koef)}{p_name}")
            else:
                terms.append(f"- {format_pecahan(abs(koef))}{p_name}")
        ekspresi[var_names[p_col]] = " ".join(terms) if terms else "0"

    # Urutkan sesuai urutan variabel
    ekspresi = {v: ekspresi[v] for v in var_names}
    return "BANYAK", ekspresi, langkah, "Jumlah pivot lebih sedikit dari jumlah variabel (terdapat variabel bebas)."


# --- TAMPILAN HASIL ---
def tampilkan_hasil(matrix_frac, var_names):
    n_vars = len(var_names)
    jenis, solusi, langkah_obe, alasan = solve_gauss_jordan(matrix_frac, n_vars, var_names)

    st.divider()
    st.subheader("2. Langkah-Langkah Eliminasi Gauss-Jordan (OBE)")
    for idx, (ket, mat) in enumerate(langkah_obe):
        st.markdown(f"**Langkah {idx}:** {ket}")
        st.latex(render_matriks_latex(mat, n_vars))

    st.divider()
    st.subheader("3. Hasil & Jenis Solusi")
    if jenis == "TUNGGAL":
        st.success(f"**Jenis Solusi: Solusi Tunggal** — {alasan}")
        hasil_str = ", ".join(f"{var_names[i]} = {format_pecahan(solusi[i])}" for i in range(n_vars))
        st.markdown(f"### `{hasil_str}`")

        st.subheader("4. Verifikasi Substitusi ke Persamaan Asli")
        for i in range(len(matrix_frac)):
            suku, total = [], Fraction(0)
            for j in range(n_vars):
                koef, val = matrix_frac[i][j], solusi[j]
                total += koef * val
                suku.append(f"({format_pecahan(koef)})({format_pecahan(val)})")
            rhs = matrix_frac[i][-1]
            status = "✅ Cocok" if total == rhs else "❌ Tidak Cocok"
            st.write(
                f"**Persamaan {i+1}:** `{' + '.join(suku)} = {format_pecahan(total)}` "
                f"(Ruas kanan: `{format_pecahan(rhs)}`) → {status}"
            )
    elif jenis == "BANYAK":
        st.warning(f"**Jenis Solusi: Solusi Banyak (Tak Hingga)** — {alasan}")
        hasil_str = ", ".join(f"{k} = {v}" for k, v in solusi.items())
        st.markdown(f"### `{hasil_str}`")
        st.info("Catatan: Variabel parameter (mis. `t`, `s`) dapat diisi bilangan real apa saja.")
    else:
        st.error(f"**Jenis Solusi: Tidak Ada Solusi** — {alasan}")


# --- ANTARMUKA PENGGUNA (UI) ---
st.divider()
mode = st.radio(
    "Mode Input:",
    ["Grid Matriks", "Ketik Persamaan"],
    horizontal=True,
)

st.subheader("1. Input Sistem Persamaan")

if mode == "Grid Matriks":
    st.caption(
        "Isi koefisien tiap variabel, lalu hasil di kolom setelah tanda **=**. "
        "Sel menerima bilangan bulat, pecahan (`1/2`), desimal (`0.5`), atau bentuk "
        "variabel seperti `x`, `-y`, `2z`."
    )
    col_n1, col_n2 = st.columns(2)
    with col_n1:
        n_vars = st.number_input("Jumlah variabel", min_value=2, max_value=6, value=3, step=1)
    with col_n2:
        n_eq = st.number_input("Jumlah persamaan", min_value=1, max_value=8, value=int(n_vars), step=1)
    n_vars, n_eq = int(n_vars), int(n_eq)

    var_names = DEFAULT_VARS[:n_vars]
    lebar = [1] * n_vars + [0.35, 1]

    # Header variabel
    header = st.columns(lebar)
    for j in range(n_vars):
        header[j].markdown(f"<div style='text-align:center'><b>{var_names[j]}</b></div>", unsafe_allow_html=True)
    header[n_vars].markdown("")
    header[n_vars + 1].markdown("<div style='text-align:center'><b>Hasil</b></div>", unsafe_allow_html=True)

    raw = []
    for i in range(n_eq):
        cols = st.columns(lebar)
        baris = []
        for j in range(n_vars):
            baris.append(cols[j].text_input(
                f"Koef {var_names[j]} (Pers. {i+1})",
                value="0",
                key=f"in_{n_vars}_{i}_{j}",
                label_visibility="collapsed",
            ))
        cols[n_vars].markdown("<div style='text-align:center; font-size:1.6em; padding-top:2px'>=</div>", unsafe_allow_html=True)
        rhs = cols[n_vars + 1].text_input(
            f"Hasil (Pers. {i+1})",
            value="0",
            key=f"rhs_{n_vars}_{i}",
            label_visibility="collapsed",
        )
        raw.append((baris, rhs))

    if st.button("Hitung Solusi SPL", type="primary", use_container_width=True):
        try:
            matrix_frac = []
            for baris, rhs in raw:
                row = [parse_koefisien_sel(baris[j], var_names[j]) for j in range(n_vars)]
                row.append(parse_nilai(rhs))
                matrix_frac.append(row)
            tampilkan_hasil(matrix_frac, var_names)
        except (ValueError, ZeroDivisionError):
            st.error(
                "Input tidak valid! Isi sel dengan angka bulat, pecahan, desimal, "
                "atau bentuk seperti `x`, `-y`, `2z`."
            )

else:
    st.caption(
        "Ketik satu persamaan per baris, variabel bebas (huruf apa saja), contoh: "
        "`2x + 3y - z = 5`. Pecahan dan desimal didukung (`1/2y`, `0.5x`)."
    )
    teks = st.text_area(
        "Persamaan:",
        value="x + y + z = 6\n2y + 5z = -4\n2x + 5y - z = 27",
        height=160,
    )
    if st.button("Hitung Solusi SPL", type="primary", use_container_width=True):
        try:
            matrix_frac, var_names = parse_persamaan(teks)
            tampilkan_hasil(matrix_frac, var_names)
        except ValueError as e:
            st.error(f"Input tidak valid! {e}")
        except ZeroDivisionError:
            st.error("Terjadi pembagian dengan nol pada input pecahan Anda.")
