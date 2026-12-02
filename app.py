import streamlit as st
from fractions import Fraction
import copy

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="SPL Solver (OBE)", layout="centered")
st.title("🧮 Matriks & SPL Solver (OBE)")
st.write("Menyelesaikan Sistem Persamaan Linear 2 atau 3 variabel menggunakan **Eliminasi Gauss-Jordan** dengan perhitungan pecahan eksak.")

# --- FUNGSI BANTU FORMAT ---
def format_pecahan(val: Fraction) -> str:
    """Mengubah objek Fraction menjadi string yang rapi."""
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"

def render_matriks_latex(matrix, n_vars):
    """Menampilkan matriks augmented dalam format LaTeX agar rapi."""
    var_names = ["x", "y", "z"][:n_vars]
    rows_str = []
    for row in matrix:
        kiri = " & ".join(format_pecahan(x) for x in row[:-1])
        kanan = format_pecahan(row[-1])
        rows_str.append(f"{kiri} & {kanan}")
    
    col_format = "c" * n_vars + "|c"
    body = " \\\\ ".join(rows_str)
    return f"\\left[\\begin{{array}}{{{col_format}}} {body} \\end{{array}}\\right]"

# --- ALGORITMA ELIMINASI GAUSS-JORDAN ---
def solve_gauss_jordan(matrix_input, n_vars):
    M = copy.deepcopy(matrix_input)
    rows = len(M)
    cols = n_vars + 1
    langkah = []
    
    langkah.append(("Matriks Augmented Awal", copy.deepcopy(M)))
    
    pivot_row = 0
    pivot_cols = []
    
    for col in range(n_vars):
        if pivot_row >= rows:
            break
            
        # 1. Cari baris dengan elemen tidak nol di kolom saat ini (Pivoting)
        sel_row = None
        for r in range(pivot_row, rows):
            if M[r][col] != 0:
                sel_row = r
                break
                
        if sel_row is None:
            # Semua elemen di bawah kolom ini bernilai 0, lanjut ke kolom berikutnya
            continue
            
        # Tukar baris jika pivot bernilai 0
        if sel_row != pivot_row:
            M[pivot_row], M[sel_row] = M[sel_row], M[pivot_row]
            langkah.append((f"Tukar Baris {pivot_row + 1} dengan Baris {sel_row + 1} (karena pivot nol)", copy.deepcopy(M)))
            
        # 2. Normalisasi baris pivot agar elemen pivot menjadi 1
        pivot_val = M[pivot_row][col]
        if pivot_val != 1:
            M[pivot_row] = [val / pivot_val for val in M[pivot_row]]
            langkah.append((f"Baris {pivot_row + 1} dibagi {format_pecahan(pivot_val)} (membuat pivot = 1)", copy.deepcopy(M)))
            
        # 3. Eliminasi elemen di atas dan di bawah pivot agar menjadi 0
        for r in range(rows):
            if r != pivot_row and M[r][col] != 0:
                faktor = M[r][col]
                M[r] = [M[r][c] - faktor * M[pivot_row][c] for c in range(cols)]
                
                tanda = "dikurangi" if faktor > 0 else "ditambah"
                nilai_abs = format_pecahan(abs(faktor))
                langkah.append((f"Baris {r + 1} {tanda} ({nilai_abs} × Baris {pivot_row + 1})", copy.deepcopy(M)))
                
        pivot_cols.append(col)
        pivot_row += 1

    # --- ANALISIS JENIS SOLUSI ---
    # Cek inkonsistensi (baris berbentuk [0 0 ... 0 | c] dengan c != 0)
    for r in range(rows):
        if all(M[r][c] == 0 for c in range(n_vars)) and M[r][-1] != 0:
            return "TIDAK ADA", None, langkah, "Terdapat baris dengan ruas kiri nol tetapi ruas kanan tidak nol (inkonsisten)."

    # Cek apakah solusi tunggal atau banyak
    if len(pivot_cols) == n_vars:
        solusi = [M[i][-1] for i in range(n_vars)]
        return "TUNGGAL", solusi, langkah, "Setiap variabel memiliki pivot utama (solusi unik)."
    else:
        # Solusi Banyak (Parameter)
        var_names = ["x", "y", "z"][:n_vars]
        param_names = ["t", "s"]
        free_cols = [c for c in range(n_vars) if c not in pivot_cols]
        
        param_map = {col: param_names[idx] for idx, col in enumerate(free_cols)}
        ekspresi_solusi = {}
        
        # Set variabel bebas sebagai parameter
        for col, p_name in param_map.items():
            ekspresi_solusi[var_names[col]] = p_name
            
        # Nyatakan variabel terikat (pivot) dalam bentuk parameter
        for r_idx, p_col in enumerate(pivot_cols):
            konstanta = M[r_idx][-1]
            terms = []
            if konstanta != 0:
                terms.append(format_pecahan(konstanta))
                
            for f_col in free_cols:
                koef = -M[r_idx][f_col]
                if koef != 0:
                    p_name = param_map[f_col]
                    if koef == 1:
                        terms.append(f"+ {p_name}" if terms else p_name)
                    elif koef == -1:
                        terms.append(f"- {p_name}")
                    elif koef > 0:
                        terms.append(f"+ {format_pecahan(koef)}{p_name}" if terms else f"{format_pecahan(koef)}{p_name}")
                    else:
                        terms.append(f"- {format_pecahan(abs(koef))}{p_name}")
                        
            ekspresi_solusi[var_names[p_col]] = " ".join(terms) if terms else "0"
            
        return "BANYAK", ekspresi_solusi, langkah, "Jumlah pivot lebih sedikit dari jumlah variabel (terdapat variabel bebas)."

# --- ANTARMUKA PENGGUNA (UI) ---
st.divider()

# Pilih jumlah variabel & contoh cepat
col_opt1, col_opt2 = st.columns([1, 2])
with col_opt1:
    n_vars = st.radio("Jumlah Variabel:", [2, 3], horizontal=True)

with col_opt2:
    preset = st.selectbox(
        "Muat Contoh / Kasus Uji (Opsional):",
        [
            "Input Manual",
        ]
    )

# Nilai default berdasarkan preset
default_vals = [[0]* (n_vars + 1) for _ in range(n_vars)]

st.subheader("1. Input Koefisien Persamaan")
st.caption("Anda dapat memasukkan bilangan bulat atau pecahan (contoh: `1/2`, `-3/4`).")

var_labels = ["x", "y", "z"][:n_vars]
matrix_asli = []

for i in range(n_vars):
    cols = st.columns(n_vars + 1)
    row_fractions = []
    for j in range(n_vars):
        with cols[j]:
            val_str = st.text_input(
                f"Koef {var_labels[j]} (Pers. {i+1})",
                value=str(default_vals[i][j]),
                key=f"in_{n_vars}_{i}_{j}"
            )
            row_fractions.append(val_str)
    with cols[-1]:
        rhs_str = st.text_input(
            f"Hasil (Pers. {i+1})",
            value=str(default_vals[i][-1]),
            key=f"rhs_{n_vars}_{i}"
        )
        row_fractions.append(rhs_str)
    matrix_asli.append(row_fractions)

# Tombol Hitung
if st.button("Hitung Solusi SPL", type="primary", use_container_width=True):
    try:
        # Konversi semua input string ke Fraction
        matrix_frac = [[Fraction(cell.strip()) for cell in row] for row in matrix_asli]
        
        jenis, solusi, langkah_obe, alasan = solve_gauss_jordan(matrix_frac, n_vars)
        
        st.divider()
        
        # --- TAMPILKAN LANGKAH OBE ---
        st.subheader("2. Langkah-Langkah Eliminasi Gauss-Jordan (OBE)")
        for idx, (ket, mat) in enumerate(langkah_obe):
            st.markdown(f"**Langkah {idx}:** {ket}")
            st.latex(render_matriks_latex(mat, n_vars))
            
        st.divider()
        
        # --- TAMPILKAN HASIL AKHIR ---
        st.subheader("3. Hasil & Jenis Solusi")
        if jenis == "TUNGGAL":
            st.success(f"**Jenis Solusi: Solusi Tunggal** — {alasan}")
            hasil_str = ", ".join([f"{var_labels[i]} = {format_pecahan(solusi[i])}" for i in range(n_vars)])
            st.markdown(f"### `{hasil_str}`")
            
            # --- VERIFIKASI SUBSTITUSI ---
            st.subheader("4. Verifikasi Substitusi ke Persamaan Asli")
            for i in range(n_vars):
                suku = []
                total = Fraction(0)
                for j in range(n_vars):
                    koef = matrix_frac[i][j]
                    val = solusi[j]
                    total += koef * val
                    suku.append(f"({format_pecahan(koef)})({format_pecahan(val)})")
                
                persamaan_teks = " + ".join(suku)
                rhs = matrix_frac[i][-1]
                status = "✅ Cocok" if total == rhs else "❌ Tidak Cocok"
                st.write(f"**Persamaan {i+1}:** `{persamaan_teks} = {format_pecahan(total)}` (Ruas kanan: `{format_pecahan(rhs)}`) → {status}")
                
        elif jenis == "BANYAK":
            st.warning(f"**Jenis Solusi: Solusi Banyak (Tak Hingga)** — {alasan}")
            hasil_str = ", ".join([f"{k} = {v}" for k, v in solusi.items()])
            st.markdown(f"### `{hasil_str}`")
            st.info("Catatan: Variabel parameter (`t` atau `s`) dapat diisi bilangan real apa saja.")
            
        else:
            st.error(f"**Jenis Solusi: Tidak Ada Solusi** — {alasan}")
            
    except ValueError:
        st.error("Input tidak valid! Pastikan semua kotak hanya berisi angka bulat atau pecahan yang benar (contoh: `2`, `-5`, `1/3`).")
    except ZeroDivisionError:
        st.error("Terjadi pembagian dengan nol pada input pecahan Anda.")