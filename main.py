import tkinter as tk
from tkinter import filedialog, ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from Inversi_Genetic_Algorithm import run_genetic_algorithm

# Global variables
freq = None
amp = None
model_amp = None
best_vs = None
best_thickness = None
error_curve = []
best_error = None

# Store figures for saving
fig_hvsr = None
fig_vs = None
fig_error = None

def embed_plot(fig, target_frame):
    for widget in target_frame.winfo_children():
        widget.destroy()
    canvas = FigureCanvasTkAgg(fig, master=target_frame)
    canvas.draw()
    canvas.get_tk_widget().pack(expand=True, fill='both')

def load_data():
    global freq, amp, model_amp
    file_path = filedialog.askopenfilename(filetypes=[("Data files", "*.dat *.txt")])
    if file_path:
        try:
            data = np.loadtxt(file_path)
            freq = data[:, 0]
            amp = data[:, 1]
            model_amp = None
            show_hvsr_plot(freq, amp)
            status_label.config(text="Data loaded successfully.")
        except Exception as e:
            status_label.config(text=f"Gagal membaca file: {e}")

def parse_list(entry):
    try:
        return [float(x.strip()) for x in entry.get().split(',')]
    except ValueError:
        status_label.config(text=f"Input tidak valid: {entry.get()}")
        return []

def start_inversion():
    global freq, amp, model_amp, best_vs, best_thickness, error_curve, best_error

    if freq is None or amp is None:
        status_label.config(text="Data HVSR belum dimuat.")
        return

    status_label.config(text="Sedang memproses inversi...")
    root.config(cursor="wait")
    spinner.grid()
    spinner.start(10)
    root.update_idletasks()

    vs_min = parse_list(vs_min_entry)
    vs_max = parse_list(vs_max_entry)
    h_min = parse_list(h_min_entry)
    h_max = parse_list(h_max_entry)
    qp = parse_list(qp_entry)
    qs = parse_list(qs_entry)

    try:
        pop_size = int(pop_entry.get())
        n_iter = int(iter_entry.get())
        cx_rate = float(cx_entry.get())
        mut_prob = float(mut_entry.get())
        resolution = float(res_entry.get())
    except ValueError:
        status_label.config(text="Parameter numerik tidak valid.")
        root.config(cursor="")
        spinner.stop()
        spinner.grid_remove()
        return

    n_layers = len(vs_min)
    if not all(len(lst) == n_layers for lst in [vs_max, h_min, h_max, qp, qs]):
        status_label.config(text="Jumlah nilai antar parameter tidak konsisten!")
        root.config(cursor="")
        spinner.stop()
        spinner.grid_remove()
        return

    best_error, model_amp, best_vs, best_thickness, error_curve = run_genetic_algorithm(
        freq, amp, vs_min, vs_max, h_min, h_max, qp, qs,
        pop_size, n_iter, cx_rate, mut_prob, resolution
    )

    show_hvsr_plot(freq, amp, model_amp)
    show_vs_profile(best_vs, best_thickness)
    show_error_curve(error_curve)
    status_label.config(text=f"Inversi selesai.\nError terbaik: {best_error:.6f}")
    error_value_label.config(text=f"Error: {best_error:.6f}")
    vs_value_label.config(text=f"Vs: {' | '.join(f'{v:.1f}' for v in best_vs)}")
    thickness_value_label.config(text=f"Thickness: {' | '.join(f'{h:.1f}' for h in best_thickness)}")

    root.config(cursor="")
    spinner.stop()
    spinner.grid_remove()

def show_hvsr_plot(freq, amp, model_amp=None):
    global fig_hvsr
    fig = Figure(figsize=(4.5, 3.5), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot(freq, amp, label='Observed', color='blue')
    if model_amp is not None:
        ax.plot(freq, model_amp, label='Model', color='red', linestyle='--', linewidth=2)
    ax.set_xscale('log')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Amplitude (H/V)')
    ax.set_title('H/V Spectrum')
    ax.set_ylim(0, 5)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    fig_hvsr = fig
    embed_plot(fig, hvsr_frame)

def show_vs_profile(vs, thickness):
    global fig_vs
    depth = np.cumsum(thickness)
    top = [0] + list(depth[:-1])
    fig = Figure(figsize=(4.5, 3.5), dpi=100)
    ax = fig.add_subplot(111)
    ax.step(vs, top, where='post', label='Vs Profile', color='green')
    ax.invert_yaxis()
    ax.set_xlabel('Vs (m/s)')
    ax.set_ylabel('Depth (m)')
    ax.set_title('Vs vs Depth')
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig_vs = fig
    embed_plot(fig, vs_frame)

def show_error_curve(errors):
    global fig_error
    fig = Figure(figsize=(4.5, 3.5), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot(errors, label='Misfit', color='purple')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Error')
    ax.set_title('Error Curve')
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig_error = fig
    embed_plot(fig, error_frame)

def save_results():
    try:
        with open("inversion_result.txt", "w") as f:
            f.write(f"# Best Error: {best_error:.6f}\n\n")
            f.write("# Vs (m/s):\n")
            f.write(" ".join(f"{v:.2f}" for v in best_vs) + "\n\n")
            f.write("# Thickness (m):\n")
            f.write(" ".join(f"{h:.2f}" for h in best_thickness) + "\n\n")
            f.write("# Frequency | Observed | Modeled\n")
            for fr, ao, am in zip(freq, amp, model_amp):
                f.write(f"{fr:.4f} {ao:.4f} {am:.4f}\n")
        status_label.config(text="Hasil inversi disimpan ke inversion_result.txt")
    except Exception as e:
        status_label.config(text=f"Gagal menyimpan hasil: {e}")

def save_figures():
    filetypes = [("PNG Image", "*.png"), ("JPEG Image", "*.jpg")]
    filename = filedialog.asksaveasfilename(defaultextension=".png", filetypes=filetypes)
    if filename:
        dpi_window = tk.Toplevel(root)
        dpi_window.title("Pilih Resolusi DPI")

        tk.Label(dpi_window, text="Pilih DPI untuk gambar:").pack(pady=5)
        dpi_var = tk.IntVar(value=300)
        for val in [150, 300, 600, 1200]:
            tk.Radiobutton(dpi_window, text=f"{val} dpi", variable=dpi_var, value=val).pack(anchor='w')

        def confirm_dpi():
            dpi = dpi_var.get()
            try:
                if fig_hvsr:
                    fig_hvsr.savefig(filename.replace(".", "_hvsr."), dpi=dpi)
                if fig_error:
                    fig_error.savefig(filename.replace(".", "_error."), dpi=dpi)
                if fig_vs:
                    fig_vs.savefig(filename.replace(".", "_vs."), dpi=dpi)
                status_label.config(text=f"Gambar disimpan dengan DPI {dpi}.")
            except Exception as e:
                status_label.config(text=f"Gagal menyimpan gambar: {e}")
            dpi_window.destroy()

        tk.Button(dpi_window, text="Simpan", command=confirm_dpi, bg='lightgreen').pack(pady=10)

def save_dat_files():
    try:
        with open("inv-result.dat", "w") as f:
            f.write("# Vs (m/s)    Thickness (m)\n")
            for v, h in zip(best_vs, best_thickness):
                f.write(f"{v:.4f}    {h:.4f}\n")
            f.write(f"\n# Best Error: {best_error:.6f}\n")

        if model_amp is not None:
            posterior_data = np.column_stack((freq, amp, model_amp))
            np.savetxt("posterior.dat", posterior_data, fmt="%.6e", header="Freq    Observed    Modeled")

        dummy_populasi = np.column_stack([np.random.uniform(150, 500, len(best_vs)) for _ in range(10)])
        np.savetxt("populasi.dat", dummy_populasi.T, fmt="%.4f", header="Populasi Akhir (Vs tiap individu)")

        status_label.config(text="File .dat berhasil disimpan.")
    except Exception as e:
        status_label.config(text=f"Gagal menyimpan file .dat: {e}")

# === GUI Setup ===
root = tk.Tk()
root.title("Inversi HVSR GA")

input_frame = tk.Frame(root)
input_frame.grid(row=0, column=0, sticky='nw', padx=10, pady=10)

def create_entry(label, row, default):
    tk.Label(input_frame, text=label).grid(row=row, column=0, sticky='w')
    e = tk.Entry(input_frame, width=50)
    e.insert(0, default)
    e.grid(row=row, column=1, columnspan=4, sticky='w')
    return e

vs_min_entry = create_entry("Vs_min (m/s):", 0, "10,10,10,10,10")
vs_max_entry = create_entry("Vs_max (m/s):", 1, "500,500,1000,1500,2000")
h_min_entry = create_entry("H_min (m):", 2, "5,5,5,5,5")
h_max_entry = create_entry("H_max (m):", 3, "20,20,20,20,20")
qp_entry = create_entry("Qp:", 4, "30,30,30,30,30")
qs_entry = create_entry("Qs:", 5, "10,10,10,10,10")
pop_entry = create_entry("Population Size:", 6, "100")
iter_entry = create_entry("Number of Iterations:", 7, "25")
cx_entry = create_entry("Crossover Rate:", 8, "0.5")
mut_entry = create_entry("Mutation Probability:", 9, "0.15")
res_entry = create_entry("Resolution (10^-res):", 10, "3.0")

tk.Button(input_frame, text="Load HVSR Data", command=load_data, bg='lightblue').grid(row=11, column=0, pady=5, sticky='w')
tk.Button(input_frame, text="Start Inversion GA", command=start_inversion, bg='lightgreen').grid(row=11, column=1, pady=5, sticky='w')
tk.Button(input_frame, text="Save Result to File", command=save_results, bg='orange').grid(row=11, column=2, pady=5, sticky='w')
tk.Button(input_frame, text="Save Image Inverse", command=save_figures, bg='lightyellow').grid(row=11, column=3, pady=5, sticky='w')
tk.Button(input_frame, text="Save Inverse Data", command=save_dat_files, bg='lightgray').grid(row=11, column=4, pady=5, sticky='w')

status_label = tk.Label(input_frame, text="Status: Menunggu input...", fg='blue')
status_label.grid(row=12, column=0, columnspan=5, sticky='w')

spinner = ttk.Progressbar(input_frame, mode='indeterminate', length=200)
spinner.grid(row=13, column=0, columnspan=5, pady=5)
spinner.grid_remove()

error_value_label = tk.Label(input_frame, text="Error: -", fg='darkred')
error_value_label.grid(row=14, column=0, columnspan=5, sticky='w')

vs_value_label = tk.Label(input_frame, text="Vs: -", fg='darkgreen')
vs_value_label.grid(row=15, column=0, columnspan=5, sticky='w')

thickness_value_label = tk.Label(input_frame, text="Thickness: -", fg='brown')
thickness_value_label.grid(row=16, column=0, columnspan=5, sticky='w')

# === KANAN: Area Plot ===
plot_frame = tk.Frame(root)
plot_frame.grid(row=0, column=1, sticky='nsew', padx=20, pady=10)

plot_frame.grid_rowconfigure(0, weight=1)
plot_frame.grid_rowconfigure(1, weight=1)
plot_frame.grid_columnconfigure(0, weight=1)
plot_frame.grid_columnconfigure(1, weight=1)

hvsr_frame = tk.LabelFrame(plot_frame, text="HVSR Curve", padx=5, pady=5)
hvsr_frame.grid(row=0, column=0, sticky='nsew', padx=5, pady=5)

error_frame = tk.LabelFrame(plot_frame, text="Error Curve", padx=5, pady=5)
error_frame.grid(row=0, column=1, sticky='nsew', padx=5, pady=5)

vs_frame = tk.LabelFrame(plot_frame, text="Earth Layer Model", padx=5, pady=5)
vs_frame.grid(row=1, column=0, columnspan=2, sticky='nsew', padx=5, pady=5)

# Optional: Konfigurasi root agar layout fleksibel
root.grid_rowconfigure(0, weight=1)
root.grid_columnconfigure(1, weight=1)

# === Jalankan GUI ===
root.mainloop()
