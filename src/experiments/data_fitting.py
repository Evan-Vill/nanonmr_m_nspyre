import numpy as np
import json
from scipy.optimize import curve_fit
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFileDialog, QLineEdit, QDoubleSpinBox, QFrame, QTabWidget, QComboBox, QSlider, QApplication
)
from PyQt6.QtGui import QFont
from pyqtgraph import SpinBox, ComboBox
from nspyre import ParamsWidget
from scipy.optimize import leastsq
import pyqtgraph.exporters

boltzmann = 1.3806503e-23
pi = np.pi

class FitterWidget(QTabWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.resize(1300, 900)

        # two tabs
        self.tab1 = DepthFit()
        self.tab2 = Fitter()

        self.addTab(self.tab1, "Depth fit")
        self.addTab(self.tab2, "General data fit")

        self.setWindowTitle("Data Fitting")


class Fitter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.data = None
        self.current_filename = None

        self.param_inputs = []
        self.param_outputs = []
        self.param_edits = []

        self.fit_widget_init()
        self.widgetlayout()
        self.resize(1300, 900)

    # ---------------- UI INIT ----------------
    def fit_widget_init(self):

        self.load_button = QPushButton("Load Data")
        self.load_button.clicked.connect(self.load_file)
        self.clear_data= QPushButton("Clear plots")
        self.clear_data.clicked.connect(self.clear_plot)
        self.save_params_btn = QPushButton("Save Params")
        self.save_params_btn.clicked.connect(self.save_params)

        self.save_plot_btn = QPushButton("Save Plot")
        self.save_plot_btn.clicked.connect(self.save_plot_image)

        self.series_box = QComboBox()
        self.series_box.addItems(['signal', 'diff', 'div', 'contrast'])

        self.display_box = QComboBox()
        self.display_box.addItems([
            'raw: average only',
            'raw: runs only',
            'raw: runs + average',
            'raw: accumulation'
        ])

        self.trial_box = QComboBox()
        self.trial_box.addItem('average')

        self.fit_model_box = QComboBox()
        self.fit_model_box.addItems([
            'auto-detect',
            'Lorentzian',
            'Double Lorentzian',
            'Rabi',
            'T1',
            'T2',
            'Decaying cos',
            'Modulated str exp'
        ])
        self.fit_model_box.currentIndexChanged.connect(
            self.update_all_plots
        )

        self.fit_domain_box = QComboBox()
        self.fit_domain_box.addItems([
            'Time domain',
            'Frequency domain'
        ])
        self.fit_domain_box.currentIndexChanged.connect(
            self.update_all_plots
        )

        self.data_title_box = QLineEdit('')

        self.linewidth_label = QLabel("Linewidth:")
        self.linewidth_value = QLineEdit("")
        self.linewidth_value.setReadOnly(True)

        # parameter widget
        self.param_widget = QGridLayout()
        self.param_widget.setVerticalSpacing(0)

        # live updates
        self.series_box.currentIndexChanged.connect(self.update_all_plots)
        self.display_box.currentIndexChanged.connect(self.update_all_plots)
        self.trial_box.currentIndexChanged.connect(self.update_all_plots)

    # ---------------- LAYOUT ----------------
    def widgetlayout(self):
        main_layout = QHBoxLayout(self)

        self.graphs = pg.GraphicsLayoutWidget()
        self.raw_plot = self.graphs.addPlot(title="Raw Data")
        self.graphs.nextRow()
        self.proc_plot = self.graphs.addPlot(title="Processed + Fit")

        control = QFrame()
        layout = QVBoxLayout()

        col1 = QVBoxLayout()
        col1.addWidget(self.load_button)
        col1.addWidget(self.save_params_btn)
        col1.addWidget(self.save_plot_btn)
        col1.addWidget(self.clear_data)

        col2 = QVBoxLayout()
        col2.addWidget(self.series_box)
        col2.addWidget(self.display_box)
        col2.addWidget(self.trial_box)
        col2.addWidget(QLabel("Fit Model:"))
        col2.addWidget(self.fit_model_box)
        col2.addWidget(QLabel("Fit Domain:"))
        col2.addWidget(self.fit_domain_box)

        col3 = QVBoxLayout()
        col3.addWidget(self.data_title_box)
        col3.addWidget(self.linewidth_label)
        col3.addWidget(self.linewidth_value)
        col3.addWidget(QLabel("Fit Parameters:"))
        col3.addLayout(self.param_widget)

        layout.addLayout(col1)
        layout.addLayout(col2)
        layout.addLayout(col3)

        control.setLayout(layout)

        main_layout.addWidget(self.graphs)
        main_layout.addWidget(control)

    # params
    def setup_param_ui(self, names, defaults, units=None):
        # clear old
        for i in reversed(range(self.param_widget.count())):
            item = self.param_widget.itemAt(i)
            if item.widget():
                item.widget().deleteLater()

        self.param_inputs = []
        self.param_edits = []
        self.param_outputs = []
        self.param_defaults = defaults
        self.param_names = names

        if units is None:
            units = [''] * len(names)

        for i, (name, val, unit) in enumerate(zip(names, defaults, units)):

            label_text = f"{name} ({unit})" if unit else name
            label = QLabel(label_text)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 1000)
            slider._min, slider._max = self._param_range(val)
            slider.setValue(
                self._slider_pos(
                    val,
                    slider._min,
                    slider._max
                )
            )
            slider.setTickPosition(QSlider.TicksBelow)
            slider.setTickInterval(100)
            current = QLineEdit(f"{val:.4g}")
            current.setReadOnly(False)

            slider.valueChanged.connect(
                self._make_slider_handler(
                    slider,
                    current
                )
            )

        
            current.editingFinished.connect(
                self._make_text_handler(
                    slider,
                    current
                )
            )

            out = QLineEdit("")
            out.setReadOnly(True)
            self.param_widget.addWidget(label, i, 0)
            self.param_widget.addWidget(slider, i, 1)
            self.param_widget.addWidget(current, i, 2)
            self.param_widget.addWidget(QLabel("→"), i, 3)
            self.param_widget.addWidget(out, i, 4)
            self.param_inputs.append(slider)
            self.param_edits.append(current)
            self.param_outputs.append(out)

    def _param_range(self, value):
        if value == 0:
            return -1.0, 1.0
        if value > 0:
            return value * 0.1, value * 10
        return value * 10, value * 0.1

    def _slider_pos(self, value, minimum, maximum):
        if maximum == minimum:
            return 500
        return int(round((value - minimum) / (maximum - minimum) * 1000))

    def _make_slider_handler(self, slider, display):
        def handler(_):
            display.setText(f"{self.slider_to_value(slider):.4g}")
            self.update_fit()
        return handler
    
    def _make_text_handler(self, slider, display):

        def handler():

            try:
                value = float(display.text())

            except ValueError:
                return

            # expand slider range if needed
            if value < slider._min:
                slider._min = value * 1.2

            if value > slider._max:
                slider._max = value * 1.2

            pos = self.value_to_slider(
                value,
                slider._min,
                slider._max
            )

            slider.blockSignals(True)

            slider.setValue(pos)

            slider.blockSignals(False)

            self.update_fit()

        return handler

    def slider_to_value(self, slider):
        return slider._min + (slider.value() / slider.maximum()) * (slider._max - slider._min)
    
    def value_to_slider(self, value, minimum, maximum):

        if maximum == minimum:
            return 500

        pos = int(
            round(
                (value - minimum)
                / (maximum - minimum)
                * 1000
            )
        )

        return max(0, min(1000, pos))

    def get_user_p0(self):

        p0 = []

        for edit in self.param_edits:

            try:
                p0.append(float(edit.text()))
            except ValueError:
                return None

        return p0
        
    def style_axes(self, plot, xlabel, ylabel, x_unit=''):
   
        if x_unit:
            plot.setLabel('bottom', f"{xlabel} ({x_unit})")
        else:
            plot.setLabel('bottom', xlabel)

        plot.setLabel('left', ylabel)

        plot.showGrid(x=True, y=True, alpha=0.3)

        # optional styling
        plot.getAxis('bottom').setTextPen('w')
        plot.getAxis('left').setTextPen('w')

        plot.getAxis('bottom').setPen('w')
        plot.getAxis('left').setPen('w')

    # ---------------- DATA LOADING ----------------
    def load_json(self, fname):
        with open(fname, 'r') as f:
            return json.load(f)

    def load_file(self, exp_type):
        fname, _ = QFileDialog.getOpenFileName(self, "Open JSON File")
        if not fname:
            return

        self.data = self.load_json(fname)
        self.current_filename = fname
        self.data_title_box.setText(fname)

        self.signal = np.array(self.data['datasets']['signal'])
        self.background = np.array(self.data['datasets']['background'])

        params = self.data.get('params', {})

        start = params.get('start')
        stop = params.get('stop')
        array_type= params.get('array_type')

        if start is None:
            start = params.get('kwargs', {}).get('start')

        if stop is None:
            stop = params.get('kwargs', {}).get('stop')

        if array_type is None:
            array_type= params.get('kwargs', {}).get('array_type')

        npts = self.signal.shape[-1]

        if start is not None and stop is not None:
            if array_type in ['geomspace']:
                self.x = np.geomspace(start, stop, npts)
            elif array_type in ['linspace']:
                self.x= np.linspace(start, stop, npts)
                
            else:
                if exp_type in ['modulated_str_exp', 't1']:
                    self.x = np.geomspace(start, stop, npts)
                else:
                    self.x = np.linspace(start, stop, npts)

        else:
            # fallback to stored x axis
            self.x = np.mean(self.signal[:, 0, :], axis=0)


        self.signal_runs = self.signal[:, 1, :]
        self.background_runs = self.background[:, 1, :]

        self.signal_avg = np.mean(self.signal_runs, axis=0)
        self.background_avg = np.mean(self.background_runs, axis=0)

        self.signal_acc = np.sum(self.signal_runs, axis=0)
        self.background_acc = np.sum(self.background_runs, axis=0)

        self.trial_box.clear()
        self.trial_box.addItem('average')
        for i in range(self.signal_runs.shape[0]):
            self.trial_box.addItem(f'run {i}')

        self.update_all_plots()

    
    def get_axis_labels(self, exp_type):

        if exp_type in ['lorentzian', 'double_lorentzian']:
            return "Frequency", "Fluorescence"

        if exp_type == 'rabi':
            return "Pulse Duration", "Signal"

        if exp_type == 't2':
            return "Evolution Time τ", "Coherence"

        if exp_type == 't1':
            return "Wait Time", "Population"

        if exp_type in ['decaying_cos', 'modulated_str_exp']:
            return "Time", "Signal"

        return "X", "Y"

    def scale_x_for_experiment(self, x, exp_type):

        x = np.asarray(x)

        if len(x) == 0:
            return x, "", 1

        xmax = np.max(np.abs(x))


        if exp_type in ['lorentzian', 'double_lorentzian']:
                
                    xlabel = getattr(self, "data", {}).get("xlabel", "")
        
                    if "GHz" in xlabel:
                        return x, "GHz", 1
        
                    if "MHz" in xlabel:
                        return x, "MHz", 1e-3
        
                    if xmax >= 1e9:
                        return x * 1e-9, "GHz", 1e-9
        
                    if xmax >= 1e6:
                        return x * 1e-6, "MHz", 1e-6
        
                    return x, "Hz", 1
        
                # --------------------------------------------------
                # TIME AXES
                # --------------------------------------------------
        
        if exp_type in ['rabi', 't1', 't2', 'decaying_cos', 'modulated_str_exp']:
        
                    if xmax < 1e-9:
                        return x * 1e12, "ps", 1e12
        
                    if xmax < 1e-6:
                        return x * 1e9, "ns", 1e9
        
                    if xmax < 1e-3:
                        return x * 1e6, "µs", 1e6
        
                    if xmax < 1:
                        return x * 1e3, "ms", 1e3
        
                    else:
                        return x, "s", 1


    def get_processed_ylabel(self, mode):
        if mode == 'signal':
            return "Signal"
        if mode == 'diff':
            return "Background - Signal"
        if mode == 'div':
            return "Signal / Background"
        if mode == 'contrast':
            return "Contrast"
        return "Y"

    # ---------------- RAW PLOT ----------------
    def update_raw_plot(self):

        if self.data is None:
            return

        exp_type = self.detect_experiment(
            self.current_filename or ''
        )

        x_plot, x_unit, _ = self.scale_x_for_experiment(
            self.x,
            exp_type
        )

        mode = self.display_box.currentText()

        self.raw_plot.clear()

        try:
            self.raw_plot.legend.scene().removeItem(self.raw_plot.legend)
        except Exception:
            pass

        self.raw_plot.addLegend()

        xlabel, ylabel = self.get_axis_labels(exp_type)

        self.style_axes(
            self.raw_plot,
            xlabel,
            ylabel,
            x_unit
        )

        if mode in ['raw: runs only', 'raw: runs + average']:

            for i in range(self.signal_runs.shape[0]):

                self.raw_plot.plot(
                    x_plot,
                    self.signal_runs[i],
                    pen=pg.mkPen('c', alpha=40),
                    name='signal (runs)' if i == 0 else None
                )

                self.raw_plot.plot(
                    x_plot,
                    self.background_runs[i],
                    pen=pg.mkPen('m', alpha=40),
                    name='background (runs)' if i == 0 else None
                )

        if mode in ['raw: average only', 'raw: runs + average']:

            self.raw_plot.plot(
                x_plot,
                self.signal_avg,
                pen=pg.mkPen('c', width=3),
                name='signal (avg)'
            )

            self.raw_plot.plot(
                x_plot,
                self.background_avg,
                pen=pg.mkPen('m', width=3),
                name='background (avg)'
            )

        if mode == 'raw: accumulation':

            self.raw_plot.plot(
                x_plot,
                self.signal_acc,
                pen=pg.mkPen('c', width=3),
                name='signal (accum)'
            )

            self.raw_plot.plot(
                x_plot,
                self.background_acc,
                pen=pg.mkPen('m', width=3),
                name='background (accum)'
            )



    # ---------------- DATA ----------------
    def get_current_data(self):
        choice = self.trial_box.currentText().strip()

        if not choice or choice == 'average':
            return self.x, self.signal_avg, self.background_avg

        try:
            idx = int(choice.split()[-1])
        except (ValueError, IndexError):
            return self.x, self.signal_avg, self.background_avg

        return self.x, self.signal_runs[idx], self.background_runs[idx]
    def make_frequency_data(self, x, y):
        """
        Convert uniformly time-domain data into FFT
        magnitude data.

        """

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        if len(x) < 4:
            return x, y

        order = np.argsort(x)
        x = x[order]
        y = y[order]

        # --------------------------------------------------------
        # CHECK FOR UNIFORM SAMPLING
        # --------------------------------------------------------

        dt_values = np.diff(x)

        if np.any(~np.isfinite(dt_values)) or np.any(dt_values <= 0):
            raise ValueError("Invalid time axis for FFT")

        dt = np.mean(dt_values)
        spacing_error = np.max(
            np.abs(dt_values - dt)
        ) / dt

        # FFT assumes uniform sampling.
        if spacing_error > 1e-3:

            print(
                f"Warning: time axis is not uniformly sampled "
                f"(relative spacing variation = {spacing_error:.3g}). "
                f"Interpolating onto a uniform grid before FFT."
            )

            x_uniform = np.linspace(
                x[0],
                x[-1],
                len(x)
            )

            y = np.interp(
                x_uniform,
                x,
                y
            )

            x = x_uniform
            dt = x[1] - x[0]

        y_centered = y - np.mean(y)
        n = len(y_centered)
        spectrum_complex = np.fft.rfft(y_centered)
        frequencies = np.fft.rfftfreq(
            n,
            d=dt
        )

        spectrum = np.abs(spectrum_complex) / n
        if n > 2:
            spectrum[1:-1] *= 2

        frequencies = frequencies[1:]
        spectrum = spectrum[1:]

        valid = (
            np.isfinite(frequencies) &
            np.isfinite(spectrum)
        )

        return (
            frequencies[valid],
            spectrum[valid]
        )

    

    # ---------------- PROCESS ----------------
    def update_processed_plot(self):

        if self.data is None:
            return

        frequency_domain = (
            self.fit_domain_box.currentText()
            == 'Frequency domain'
        )

        user_model = self.get_fit_model_from_dropdown()

        if user_model:
            exp_type = user_model
        elif self.fit_domain_box.currentText() == 'Frequency domain':
            exp_type = 'lorentzian'
        else:
            exp_type = self.detect_experiment(
                self.current_filename or ''
            )

        x, sig, bg = self.get_current_data()

        mode = self.series_box.currentText()

        if mode == 'signal':
            y = sig
        elif mode == 'diff':
            y = bg - sig
        elif mode == 'div':
            y = np.divide(
                sig,
                bg,
                out=np.zeros_like(sig, dtype=float),
                where=bg != 0
            )
        elif mode == 'contrast':
            denom = bg + sig
            y = np.divide(
                bg - sig,
                denom,
                out=np.zeros_like(sig, dtype=float),
                where=denom != 0
            )
        else:
            y = sig

        if frequency_domain:
            try:
                x, y = self.make_frequency_data(x, y)
            except Exception as e:
                print("FFT failed:", e)
                return

            exp_type = 'lorentzian'
        elif user_model:
            exp_type = user_model
        else:
            exp_type = self.detect_experiment(
                self.current_filename or ''
            )

        # Calculate display coordinates only after FFT conversion.
        x_plot, x_unit, self.x_scale = self.scale_x_for_experiment(
            x,
            exp_type
        )

        self.proc_plot.clear()

        xlabel, _ = self.get_axis_labels(exp_type)

        ylabel = self.get_processed_ylabel(mode)

        self.style_axes(
            self.proc_plot,
            xlabel,
            ylabel,
            x_unit
        )

        self.proc_plot.plot(
            x_plot,
            y,
            pen='r'
        )

        self.proc_x = x
        self.proc_y = y
        self.proc_x_plot = x_plot
        self.proc_x_unit = x_unit
        self.proc_exp_type = exp_type


    # ---------------- MODELS ----------------
    def lorentzian(self, x, A, x0, gamma, C):
        return C + A * (gamma ** 2 / ((x - x0) ** 2 + gamma ** 2))

    def decaying_cosine(self, x, A, f, tau, phi, C):
        return A * np.cos(2 * np.pi * f * x + phi) * np.exp(-x / tau) + C

    def stretched_exp(self, x, A, tau, beta, C):
        return A * np.exp(-(x / tau) ** beta) + C
    
    def hyperfine_double_lorentzian(self,x,A1,A2,x0,split,gamma,C):
        x1 = x0 - split / 2
        x2 = x0 + split / 2

        return (C+ A1 * (gamma**2 / ((x - x1)**2 + gamma**2))+ A2 * (gamma**2 / ((x - x2)**2 + gamma**2)))

    def decaying_cosine(self,x,A,f,tau,phi,C):
        return (C+ A* np.exp(-x / tau)* np.cos(2 * np.pi * f * x + phi))
    
    def mod_stretched_exponential(self, x, A, T, n, a1, f1, phi1, a2, f2, phi2):
        return A * np.exp(-(x / T)**n) * (1 - a1 * np.sin(2 * np.pi * f1 * x / 4 + phi1)**2) * (1 - a2 * np.sin(2 * np.pi * f2 * x / 4 + phi2)**2)


    def detect_experiment(self, fname):

        fname = str(fname).lower()

        if 'odmr' in fname:
            return 'lorentzian'

        if 'echo' in fname or 't2' in fname or 'xy8' in fname:
            return 't2'

        if 't1' in fname:
            return 't1'

        if 'rabi' in fname:
            return 'rabi'

        return 'unknown'

    def get_fit_model_from_dropdown(self):
        """Get the user-selected fit model from dropdown"""
        selection = self.fit_model_box.currentText()
        if selection == 'auto-detect':
            return None
        return selection.lower().replace(' ', '_')

    # ---------------- FIT ----------------
    def update_fit(self):

        if self.data is None:
            return
        self.proc_plot.clear()

        x = getattr(self, 'proc_x', None)
        y = getattr(self, 'proc_y', None)

        if x is None or y is None:
            return

        # --------------------------------------------------------
        # MODEL SELECTION
        # --------------------------------------------------------

        user_model = self.get_fit_model_from_dropdown()

        if user_model:
            exp_type = user_model
        elif self.fit_domain_box.currentText() == 'Frequency domain':
            exp_type = 'lorentzian'
        else:
            exp_type = self.detect_experiment(
                self.current_filename or ''
            )

        bounds = (-np.inf, np.inf)

        # ========================================================
        # DOUBLE LORENTZIAN
        # ========================================================

        self.proc_plot.plot(
            x,
            y,
            pen=None,
            symbol='o',
            symbolSize=5,
            symbolBrush='w',
            name='data'
        )

        if exp_type in ('double_lorentzian'):
        
                model = self.hyperfine_double_lorentzian
    
                names = [
                    'A1',
                    'A2',
                    'x0',
                    'split',
                    'gamma',
                    'C'
                ]
    
                units = [
                    '',
                    '',
                    'Hz',
                    'Hz',
                    'Hz',
                    ''
                ]
    
                y_mean = np.mean(y)
                y_dev = y - y_mean
    
                sorted_idx = np.argsort(y_dev)
    
                idx1 = sorted_idx[0]
                idx2 = sorted_idx[1]
    
                x1 = x[idx1]
                x2 = x[idx2]
    
                x0_guess = 0.5 * (x1 + x2)
    
                split_guess = abs(x2 - x1)
    
                if split_guess <= 0:
                    split_guess = 2.16e6
    
                gamma_guess = max(
                    split_guess / 4,
                    (x.max() - x.min()) * 0.01
                )
    
                defaults = [
                    y_dev[idx1],
                    y_dev[idx2],
                    x0_guess,
                    split_guess,
                    gamma_guess,
                    y_mean
                ]
    
                bounds = (
                    [
                        -np.inf,
                        -np.inf,
                        x.min(),
                        0,
                        0,
                        -np.inf
                    ],
                    [
                        np.inf,
                        np.inf,
                        x.max(),
                        x.max() - x.min(),
                        np.inf,
                        np.inf
                    ]
                )


        # ========================================================
        # LORENTZIAN
        # ========================================================

        elif exp_type in ('lorentzian'):
            model= self.lorentzian

            names = [
                'A',
                'x0',
                'gamma',
                'C'
            ]

            units = [
                '',
                'Hz',
                'Hz',
                ''
            ]

            # Guess params
            C_guess = np.median(y)

            idx = np.argmax(np.abs(y - C_guess))

            x0_guess = x[idx]

            A_guess = y[idx] - C_guess

            scan_width = np.ptp(x)

            gamma_guess = max(
                scan_width * 0.02,
                np.finfo(float).eps
            )

            defaults = [
                A_guess,
                x0_guess,
                gamma_guess,
                C_guess
            ]

            bounds = (
                [
                    -np.inf,
                    x.min(),
                    np.finfo(float).eps,
                    -np.inf
                ],
                [
                    np.inf,
                    x.max(),
                    np.inf,
                    np.inf
                ]
            )
        

        # ========================================================
        # RABI
        # ========================================================

        elif exp_type == 'rabi':

            model = self.decaying_cosine

            names = ['A', 'f', 'tau', 'phi', 'C']

            units = ['', 'Hz', 's', 'rad', '']

            defaults = [
                0.5 * np.ptp(y),
                1 / (x[1] - x[0]) / 10,
                (x[-1] - x[0]) / 2,
                0,
                np.mean(y)
            ]

            bounds = (
                [
                    -np.inf,
                    0,
                    1e-9,
                    -2*np.pi,
                    -np.inf
                ],
                [
                    np.inf,
                    np.inf,
                    np.inf,
                    2*np.pi,
                    np.inf
                ]
            )

        # ========================================================
        # T1 / T2
        # ========================================================

        elif exp_type in ['t1', 't2']:

            model = self.stretched_exp

            names = ['A', 'tau', 'beta', 'C']

            units = ['', 's', '', '']

            defaults = [
                np.max(y) - np.min(y),
                (x[-1] - x[0]) / 2,
                1,
                np.min(y)
            ]

            bounds = (
                [
                    -np.inf,
                    1e-9,
                    0,
                    -np.inf
                ],
                [
                    np.inf,
                    np.inf,
                    5,
                    np.inf
                ]
            )

        # ========================================================
        # MODULATED DECAY
        # ========================================================

        elif exp_type == 'decaying_cos':

            model = self.decaying_cosine
            names = ['A', 'f', 'tau', 'phi', 'C']
            units = ['', 'Hz', 's', 'rad', '']

            
            x_fit = x - np.min(x)
            y_offset = np.mean(y)
            y_centered = y - y_offset

            
            dt = np.mean(np.diff(x_fit))
            yf = np.fft.rfft(y_centered)
            xf = np.fft.rfftfreq(len(x_fit), dt)
            mag = np.abs(yf)

          
            mag[0] = 0

            peak_idx = np.argmax(mag)
            f_guess = xf[peak_idx]
            if f_guess <= 0:
                f_guess = 1 / (x_fit[-1] - x_fit[0])

            A_guess = 0.5 * np.ptp(y)

            tau_guess = (x_fit[-1] - x_fit[0]) / 2

            phi_guess = 0

            defaults = [
                A_guess,
                f_guess,
                tau_guess,
                phi_guess,
                y_offset
            ]

            bounds = (
                [
                    -10 * np.ptp(y),
                    0,
                    1e-9,
                    -2*np.pi,
                    -np.inf
                ],
                [
                    10 * np.ptp(y),
                    1 / dt,
                    np.inf,
                    2*np.pi,
                    np.inf
                ]
            )

        elif exp_type == 'modulated_str_exp':

            model = self.mod_stretched_exponential

            names = [
                'A',
                'T',
                'n',
                'a1',
                'f1',
                'phi1',
                'a2',
                'f2',
                'phi2'
            ]

            units = [
                '',
                's',
                '',
                '',
                'Hz',
                'rad',
                '',
                'Hz',
                'rad'
            ]

            span = x[-1] - x[0]

            defaults = [
                np.max(y),      # A
                span / 2,       # T
                1.0,            # n
                0.1,            # a1
                1 / span,       # f1
                0.0,            # phi1
                0.1,            # a2
                2 / span,       # f2
                0.0             # phi2
            ]

            bounds = (
                [
                    -np.inf,
                    1e-9,
                    0,
                    0,
                    0,
                    -2*np.pi,
                    0,
                    0,
                    -2*np.pi
                ],
                [
                    np.inf,
                    np.inf,
                    5,
                    1,
                    np.inf,
                    2*np.pi,
                    1,
                    np.inf,
                    2*np.pi
                ]
            )
        else:
            return

        # --------------------------------------------------------
        # BUILD PARAMETER UI
        # --------------------------------------------------------

        if getattr(self, "_current_model", None) != exp_type:

            self.setup_param_ui(
                names,
                defaults,
                units
            )

            self._current_model = exp_type

        # --------------------------------------------------------
        # USER INITIAL GUESSES
        # --------------------------------------------------------

        p0 = self.get_user_p0()

        if p0 is None:
            p0 = defaults

        # --------------------------------------------------------
        # FIT
        # --------------------------------------------------------

        try:

            if exp_type == 'decaying_cos':

                params, _ = curve_fit(
                    model,
                    x_fit,
                    y,
                    p0=p0,
                    bounds=bounds,
                    method='trf',
                    maxfev=50000
                )

                yfit = model(
                    x_fit,
                    *params
                )

            else:

                params, _ = curve_fit(
                    model,
                    x,
                    y,
                    p0=p0,
                    bounds=bounds,
                    method='trf',
                    maxfev=50000
                )

                yfit = model(
                    x,
                    *params
                )

        except Exception as e:

            print("Fit failed:", e)

            return

        # --------------------------------------------------------
        # PLOTTING
        # --------------------------------------------------------

        x_plot, x_unit, scale = self.scale_x_for_experiment(
            x,
            exp_type
        )

        try:
            self.proc_plot.legend.scene().removeItem(
                self.proc_plot.legend
            )
        except Exception:
            pass

        self.proc_plot.addLegend()

        xlabel, _ = self.get_axis_labels(exp_type)

        ylabel = self.get_processed_ylabel(
            self.series_box.currentText()
        )

        self.style_axes(
            self.proc_plot,
            xlabel,
            ylabel,
            x_unit
        )

        if exp_type == 'double_lorentzian':
            A1, A2, x0, split, gamma, C = params
            x1 = x0 - split / 2
            x2 = x0 + split / 2

            component1 = C + A1 * gamma**2 / (
                (x - x1)**2 + gamma**2
            )
            component2 = C + A2 * gamma**2 / (
                (x - x2)**2 + gamma**2
            )

            self.proc_plot.plot(
                x_plot, component1,
                pen=pg.mkPen('y', width=2, style=Qt.DashLine),
                name='Lorentzian 1'
            )
            self.proc_plot.plot(
                x_plot, component2,
                pen=pg.mkPen('c', width=2, style=Qt.DashLine),
                name='Lorentzian 2'
            )

            self.proc_plot.plot(
                x_plot,
                yfit,
                pen=pg.mkPen('g', width=3),
                name='combined fit'
            )


        else: 
            self.proc_plot.plot(
            x_plot,
            y,
            pen=None,
            symbol='o',
            symbolSize=5,
            symbolBrush='w',
            name='data'
        )

            self.proc_plot.plot(
            x_plot,
            yfit,
            pen=pg.mkPen('g', width=3),
            name='fit'
        )

        # --------------------------------------------------------
        # PARAMETER OUTPUTS
        # --------------------------------------------------------

        # scale displayed frequency to visible units
        display_params = list(params)

        if exp_type in ['rabi', 'decaying_cos']:

            freq_unit = "Hz"

            # convert fitted frequency into displayed reciprocal units

            if x_unit == "ms":
                display_params[1] *= 1e-3
                freq_unit = "kHz"

            elif x_unit == "µs":
                display_params[1] *= 1e-6
                freq_unit = "MHz"

            elif x_unit == "ns":
                display_params[1] *= 1e-9
                freq_unit = "GHz"

            elif x_unit == "ps":
                display_params[1] *= 1e-12
                freq_unit = "THz"

            self.param_widget.itemAtPosition(
                1,
                0
            ).widget().setText(f"f ({freq_unit})")

        # ODMR linewidth / center scaling
        elif exp_type == 'lorentzian':

            freq_scale = scale

            display_params[1] *= freq_scale
            display_params[2] *= freq_scale

            freq_unit = x_unit

            self.param_widget.itemAtPosition(
                1, 0
            ).widget().setText(f"x0 ({freq_unit})")

            self.param_widget.itemAtPosition(
                2, 0
            ).widget().setText(f"gamma ({freq_unit})")

        elif exp_type == 'double_lorentzian':

            freq_scale = scale

            display_params[2] *= freq_scale
            display_params[3] *= freq_scale
            display_params[4] *= freq_scale

            freq_unit = x_unit

            self.param_widget.itemAtPosition(
                2,
                0
            ).widget().setText(f"x0 ({freq_unit})")

            self.param_widget.itemAtPosition(
                3,
                0
            ).widget().setText(f"split ({freq_unit})")

            self.param_widget.itemAtPosition(
                4,
                0
            ).widget().setText(f"gamma ({freq_unit})")

        for val, out in zip(display_params, self.param_outputs):
            out.setText(f"{val:.5g}")

        # calculate linewidth for Lorentzian-type fits
        if exp_type == 'lorentzian':
            linewidth = 2 * display_params[2]
            self.linewidth_value.setText(
                f"{linewidth:.5g} {x_unit}"
            )

        elif exp_type == 'double_lorentzian':
            linewidth = 2 * display_params[4]
            self.linewidth_value.setText(
                f"{linewidth:.5g} {x_unit}"
            )

        else:
            self.linewidth_value.clear()

        r2 = self.compute_r2(
            y,
            yfit
        )

        self.proc_plot.setTitle(
            f"Processed + Fit   (R² = {r2:.5f})"
        )


    def compute_r2(self, y, yfit):
        ss_res = np.sum((y - yfit) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot if ss_tot != 0 else 0)

    # ---------------- MASTER ----------------
    def update_all_plots(self):
        if self.data is None:
            return

        self.update_raw_plot()
        self.update_processed_plot()
        self.update_fit()

    def clear_plot(self):
        # clear plots
        self.raw_plot.clear()
        self.proc_plot.clear()

        # clear stored processed data
        self.proc_x = None
        self.proc_y = None

        # clear parameter outputs
        for out in self.param_outputs:
            out.clear()

        # optional: reset title
        self.data_title_box.clear()

    def save_params(self):
        if self.current_filename is None:
            return

        if not getattr(self, "param_outputs", None):
            return

        if not hasattr(self, "param_defaults"):
            return

        fname, _ = QFileDialog.getSaveFileName(self, "Save Parameters", self.current_filename, "Text Files (*.txt)")

        if not fname:
            return

        linewidth_text = self.linewidth_value.text().strip()

        try:
            with open(fname, 'w') as f:
                f.write(f"File: {self.current_filename}\n\n")
                f.write("Fit Parameters:\n")
                f.write("Guess .... Fit Result\n\n")

                for label_item, out in zip(range(len(self.param_outputs)), self.param_outputs):
                        name_widget = self.param_widget.itemAtPosition(label_item, 0)
                        if name_widget is None or name_widget.widget() is None:
                            continue

                        name = name_widget.widget().text()
                        guess = self.param_defaults[label_item]
                        value = out.text()
                        if value:
                            f.write(f"{name}: {guess:.4g} .... {value}\n")

                if linewidth_text: 
                    f.write(f"\nLinewidth: {linewidth_text}\n")

        except Exception as e:
            print(f"Save params failed: {e}")

    def save_plot_image(self):
        fname, _ = QFileDialog.getSaveFileName(
            self, "Save Plot Image", self.current_filename, "JPG Files (*.jpg)"
        )
        if not fname:
            return

        try:
            exporter = pg.exporters.ImageExporter(self.graphs.scene())
            exporter.export(fname)
        except:
            pass



class DepthFit(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.data = None

        self.fit_widget_init()
        self.widgetlayout()

    def get_spin_value(self, SpinBox):
        return SpinBox.value()

    def load_json_data(self, fname):
        with open(fname, 'r') as f:
            return json.load(f)

    def fit_widget_init(self):
        self.plot_button = QPushButton("Load + Plot Raw Data")
        self.plot_button.clicked.connect(self.plot_t2_data)

        self.calc_fit_button = QPushButton("Calculate Fit")
        self.calc_fit_button.clicked.connect(self.depth_fit)

        self.n_cpmg_box = SpinBox(value=8, prefix='cpmg')
        self.n_cpmg_box.setFixedHeight(30)

        self.pi_pulse_box = SpinBox(value=0, prefix='pi pulse, ns')
        self.pi_pulse_box.setFixedHeight(30)

        self.lowbound = SpinBox(value=0, prefix='signal min')
        self.highbound = SpinBox(value=1, prefix='signal max')

        self.results_box1 = QLineEdit('')
        self.results_box2 = QLineEdit('')
        self.data_title_box = QLineEdit('')

        self.fit_params_widget = ParamsWidget({
            'a1': {'display_text': 'Est. amplitude:', 'widget': SpinBox(value=1)},
            't2': {'display_text': 'Est. t2:', 'widget': SpinBox(value=1)},
            'n': {'display_text': 'Est. n:', 'widget': SpinBox(value=1)},
            'C0': {'display_text': 'Est. C0:', 'widget': SpinBox(value=0)},
        },
        get_param_value_funs={SpinBox: self.get_spin_value},
        )

    def widgetlayout(self):
        main_layout = QVBoxLayout(self)

        self.graphs = pg.GraphicsLayoutWidget()

        self.raw_plot = self.graphs.addPlot(title="Raw Data")
        self.fit_plot = self.graphs.addPlot(title="Fit Data")
        self.norm_plot = self.graphs.addPlot(title="Normalized Data")

        self.frame = QFrame(self)
        self.frame_layout = QHBoxLayout()

        sub1 = QVBoxLayout()
        sub1.addWidget(self.plot_button)
        sub1.addWidget(self.calc_fit_button)
        sub1.addWidget(self.lowbound)
        sub1.addWidget(self.highbound)

        sub2 = QVBoxLayout()
        sub2.addWidget(self.n_cpmg_box)
        sub2.addWidget(self.pi_pulse_box)
        sub2.addWidget(self.fit_params_widget)

        sub3 = QVBoxLayout()
        sub3.addWidget(self.results_box1)
        sub3.addWidget(self.results_box2)
        sub3.addWidget(self.data_title_box)

        self.frame_layout.addLayout(sub1)
        self.frame_layout.addLayout(sub2)
        self.frame_layout.addLayout(sub3)

        self.frame.setLayout(self.frame_layout)

        main_layout.addWidget(self.graphs)
        main_layout.addWidget(self.frame)

    # RAW DATA
    def plot_t2_data(self):

        fname, _ = QFileDialog.getOpenFileName(self, "Open JSON File")
        if not fname:
            return

        self.data = self.load_json_data(fname)
        self.data_title_box.setText(f'{fname}')

        signal = np.array(self.data['datasets']['signal'])
        backgr = np.array(self.data['datasets']['background'])

        signal_data = np.sum(signal[:, 1, :], axis=0)
        backgr_data = np.sum(backgr[:, 1, :], axis=0)
        x_values = np.mean(signal[:, 0, :], axis=0)

        diff = backgr_data - signal_data

        self.x = x_values[3:-3:1]
        self.y = diff[3:-3:1]

        self.raw_plot.clear()
        self.raw_plot.plot(self.x, self.y, pen='y', symbol='o')


    # FIT + NORMALIZATION
    def depth_fit(self):

        NVPulse = (self.pi_pulse_box.value())/ 1000
        x_us= self.x + NVPulse
        a = self.lowbound.value()
        b = self.highbound.value()
        SignalArea = [a, b]  # [us]

        mask_dip = (x_us > SignalArea[0]) & (x_us < SignalArea[1])
        x_bg = x_us[~mask_dip]
        y_bg = self.y[~mask_dip]


        # Background exponential fit
        def background_func(x, A1, t2, n, C0):
            return A1 * np.exp(-(x / t2) ** n) + C0

        fun_kwargs = dict(**self.fit_params_widget.all_params())

        A1= fun_kwargs['a1'],
        t2= fun_kwargs['t2'],
        n= fun_kwargs['n'],
        C0= fun_kwargs['C0'],

        p0 = [A1, t2, n, C0]
        poptbg, poptcov = curve_fit(background_func, x_bg, y_bg, p0=p0)

        y_fit = background_func(self.x, *poptbg)
        y_norm = self.y / y_fit

        # ---- Plot Fit ----
        self.fit_plot.clear()
        self.fit_plot.plot(self.x, self.y, pen=None, symbol='o')
        self.fit_plot.plot(self.x, y_fit, pen='r')

        x_s = x_us / 10 ** 6
        Sf=100
        Sf2=100

        N= self.n_cpmg_box.value()
        rho = 68 * 10 ** 27
        u0 = 4 * np.pi * 10 ** (-7)
        gammaE = 1.76 * 10 ** 11
        gammaN = 2.68 * 10 ** 8
        hbar = 1.05457 * 10 ** (-34)

        def depth_fitting_function(x, dNV, omegaL, T2n):
            return np.exp(-2 * (gammaE ** 2) * rho * (u0 * hbar * gammaN / (4 * np.pi)) ** 2 * (
                        5 * np.pi / (96 * dNV ** 3)) * 2 * (omegaL / Sf2) ** 2 / (
                                      1 + (omegaL / Sf2) ** 2 * ((omegaL * Sf) - (np.pi / x)) ** 2) ** 2 * (
                                      np.exp(-N * x / (T2n / Sf2)) * (
                                          (1 - (omegaL / Sf2) ** 2 * ((omegaL * Sf) - (np.pi / x)) ** 2) * np.cos(
                                      N * x * ((omegaL * Sf) - (np.pi / x))) - 2 * (omegaL / Sf2) * (
                                                      (omegaL * Sf) - (np.pi / x)) * np.sin(
                                      N * x * ((omegaL * Sf) - (np.pi / x)))) + N * x / (T2n / Sf2) * (
                                                  1 + (omegaL / Sf2) ** 2 * ((omegaL * Sf) - (np.pi / x)) ** 2) + (
                                                  omegaL / Sf2) ** 2 * (((omegaL * Sf) - np.pi / x) ** 2) - 1) / (
                                      np.pi ** 2))

        # Depth fit parameters (SI units)
        dNV0 = 6 * 10 ** (-9)
        omegaL0 = 5.35 * 10 ** (6) / Sf
        T2n0 = 10 * 10 ** (-6) * Sf2
        beta0 = [dNV0, omegaL0, T2n0]

        popt_fit, pcov = curve_fit(depth_fitting_function, x_s, y_norm, p0=beta0)

        x_fine = np.linspace(np.min(x_s), np.max(x_s), 1000)

        # ---- Plot Normalized ----
        self.norm_plot.clear()
        self.norm_plot.plot(x_fine*(10e6), depth_fitting_function(x_fine, *popt_fit))
        self.norm_plot.plot(x_s*(10e6), y_norm, symbol='o')


        #print("NV Depth = {:.2f} nm".format(popt_fit[0] * 1e9))
        #print("Larmor = {:.2f} rad/s".format(popt_fit[1] * 100))
        self.results_box1.setText(f"NV Depth= {popt_fit[0]* 1e9: .4f} nm")
        self.results_box2.setText(f'Larmor= {(popt_fit[1])/1000 :.4f} MHz')


