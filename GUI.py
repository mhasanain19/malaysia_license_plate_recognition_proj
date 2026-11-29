"""
=============================================================================
GUI MODULE - Malaysian LPR & SIS System
=============================================================================
Modern Glass-Morphism UI with Smooth Animations & Premium Aesthetics
Enhanced Visual Hierarchy, Gradient Effects, and Responsive Design
=============================================================================
"""

import os
import threading
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk, ImageDraw  # type: ignore
import cv2                       # type: ignore

from lpr_core import detect_plate
from sis_core  import process_plate_sis
from storage   import (
    project_path,
    setup_folders,
    save_trusted_record,
    update_sis_record,
)

# -----------------------------------------------------------------------------
# CONSTANTS
# -----------------------------------------------------------------------------

IMAGE_FOLDER     = project_path("images_to_test")
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# Modern Premium Palette - Dark mode (black/gray) with accent colors
C_BG        = "#0F0F0F"  # Almost black background
C_SURFACE   = "#1A1A1A"  # Dark gray surface
C_CARD      = "#0F0F0F"  # Card backgrounds (black)
C_BORDER    = "#2A2A2A"  # Darker borders
C_BORDER_HI = "#3A3A3A"  # Highlighted borders
C_AMBER     = "#D4A574"  # Muted gold accent
C_AMBER_DIM = "#A0826D"  # Darker amber
C_AMBER_LO  = "#2A2418"  # Muted amber
C_CYAN      = "#6DB3D0"  # Softer cyan
C_GREEN     = "#7CB342"  # Softer green
C_RED       = "#EF5350"  # Softer red
C_LPR_RED   = "#FF4D4D"  # LPR result accent
C_SIS_BLUE  = "#36BFFA"  # SIS result accent
C_LPR_BG    = "#1B1111"  # Dark red-tinted row
C_SIS_BG    = "#101A24"  # Dark blue-tinted row
C_RECORD_BG = "#17111F"  # Dark purple-tinted row
C_ORANGE    = "#FF8A65"  # Softer orange
C_PURPLE    = "#9C6BA8"  # Softer purple
C_TEXT      = "#CCCCCC"  # Light gray text
C_TEXT_DIM  = "#888888"  # Dimmed text (medium gray)
C_TEXT_HI   = "#E0E0E0"  # High contrast text

# Modern Fonts
F_TITLE   = ("Segoe UI", 14, "bold")
F_HEADING = ("Segoe UI", 11, "bold")
F_LABEL   = ("Segoe UI",  9, "bold")
F_MONO    = ("Consolas", 11)
F_MONO_LG = ("Consolas", 14, "bold")
F_MONO_XL = ("Consolas", 18, "bold")
F_BODY    = ("Segoe UI", 10)
F_SMALL   = ("Segoe UI",  8)


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------

# Modern Color Utilities
def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def _rgb_to_hex(r, g, b):
    return f"#{r:02x}{g:02x}{b:02x}"

def _lerp_color(c1, c2, t):
    r1, g1, b1 = _hex_to_rgb(c1)
    r2, g2, b2 = _hex_to_rgb(c2)
    r = int(r1 + (r2 - r1) * t)
    g = int(g1 + (g2 - g1) * t)
    b = int(b1 + (b2 - b1) * t)
    return f"#{r:02x}{g:02x}{b:02x}"

def _shade_color(color, factor=0.8):
    """Darken color by multiplying RGB values."""
    r, g, b = _hex_to_rgb(color)
    return _rgb_to_hex(int(r * factor), int(g * factor), int(b * factor))

def _tint_color(color, factor=1.3):
    """Lighten color by multiplying RGB values."""
    r, g, b = _hex_to_rgb(color)
    return _rgb_to_hex(min(255, int(r * factor)), min(255, int(g * factor)), min(255, int(b * factor)))


# Modern Gradient Generator
def _create_gradient(width, height, color1, color2, vertical=True):
    """Create a smooth gradient image."""
    img = Image.new('RGB', (width, height))
    draw = ImageDraw.Draw(img)
    
    r1, g1, b1 = _hex_to_rgb(color1)
    r2, g2, b2 = _hex_to_rgb(color2)
    
    if vertical:
        for i in range(height):
            ratio = i / max(height - 1, 1)
            r = int(r1 + (r2 - r1) * ratio)
            g = int(g1 + (g2 - g1) * ratio)
            b = int(b1 + (b2 - b1) * ratio)
            draw.line([(0, i), (width, i)], fill=(r, g, b))
    else:
        for i in range(width):
            ratio = i / max(width - 1, 1)
            r = int(r1 + (r2 - r1) * ratio)
            g = int(g1 + (g2 - g1) * ratio)
            b = int(b1 + (b2 - b1) * ratio)
            draw.line([(i, 0), (i, height)], fill=(r, g, b))
    
    return img



# =============================================================================
# MODERN PREMIUM WIDGETS
# =============================================================================

class ModernButton(tk.Frame):
    """Ultra-modern flat button with smooth hover effects - NO shimmer lines."""

    def __init__(self, parent, text, command, width=220, height=44,
                 style="primary", **kw):
        super().__init__(parent, width=width, height=height,
                         bg=C_SURFACE, highlightthickness=0, **kw)
        self.pack_propagate(False)
        
        self._text    = text
        self._command = command
        self._style   = style
        self._width   = width
        self._height  = height
        self._enabled = True
        self._hover   = False
        self._pressed = False
        self._canvas = tk.Canvas(
            self, width=width, height=height,
            bg=C_SURFACE, highlightthickness=0,
            relief="flat", cursor="hand2"
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)
        self._canvas.bind("<Enter>", self._on_enter)
        self._canvas.bind("<Leave>", self._on_leave)
        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<ButtonRelease-1>", self._on_click)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_click)
        self._draw()

    def _get_colors(self):
        if self._style == "primary":
            bg = "#201528" if self._pressed else ("#171122" if self._hover else "#0D1B2A")
            border = C_PURPLE
            text_col = C_PURPLE if self._pressed else C_TEXT_HI
            return bg, border, text_col
        elif self._style == "success":
            bg = "#102615" if self._hover else "#0D1B2A"
            border = C_GREEN
            text_col = C_GREEN
            return bg, border, text_col
        elif self._style == "danger":
            bg = "#2A1010" if self._hover else "#0D1B2A"
            border = C_RED
            text_col = C_RED
            return bg, border, text_col
        else:
            bg = "#1A3A52" if self._hover else "#0D1B2A"
            border = "#7FA3BF" if self._hover else "#2D5F7F"
            text_col = "#E8F4F8"
            return bg, border, text_col

    def _draw(self):
        self._canvas.delete("all")
        
        if not self._enabled and self._style != "success":
            bg, border, text_col = "#0D1B2A", "#2D5F7F", "#7FA3BF"
        else:
            bg, border, text_col = self._get_colors()
        
        # Smooth rounded rectangle button
        radius = 8
        self._canvas.create_rectangle(
            1, 1, self._width - 1, self._height - 1,
            fill=bg, outline=border, width=2
        )
        
        # Draw corners with smooth curves by overlapping
        self._canvas.create_arc(
            1, 1, radius*2, radius*2,
            start=90, extent=90, fill=bg, outline=border, width=2
        )
        self._canvas.create_arc(
            self._width - radius*2 - 1, 1, self._width - 1, radius*2,
            start=0, extent=90, fill=bg, outline=border, width=2
        )
        self._canvas.create_arc(
            1, self._height - radius*2 - 1, radius*2, self._height - 1,
            start=180, extent=90, fill=bg, outline=border, width=2
        )
        self._canvas.create_arc(
            self._width - radius*2 - 1, self._height - radius*2 - 1,
            self._width - 1, self._height - 1,
            start=270, extent=90, fill=bg, outline=border, width=2
        )
        
        # Text - clean and simple
        text_color = text_col if (self._enabled or self._style == "success") else "#7FA3BF"
        text_font = (
            ("Segoe UI", 11, "bold")
            if self._style == "primary" and self._pressed
            else (("Segoe UI", 11) if self._style == "primary" else F_HEADING)
        )
        self._canvas.create_text(
            self._width // 2, self._height // 2,
            text=self._text, font=text_font,
            fill=text_color, anchor="center"
        )

    def _on_enter(self, _=None):
        if self._enabled:
            self._hover = True
            self._draw()

    def _on_leave(self, _=None):
        self._hover = False
        self._pressed = False
        self._draw()

    def _on_press(self, _=None):
        if self._enabled:
            self._pressed = True
            self._draw()

    def _on_click(self, _=None):
        if self._enabled and self._command:
            self._pressed = False
            self._draw()
            self._command()

    def config_state(self, enabled: bool):
        self._enabled = enabled
        self._draw()



# Legacy alias for compatibility
ScanButton = ModernButton


class _DataRowInternal:
    """Internal class for data row representation with proper type hints."""
    
    def __init__(self, var, lbl, set_callback):
        self._var = var
        self._lbl = lbl
        self._set_callback = set_callback
    
    def set(self, value, color=None):
        self._set_callback(self._lbl, self._var, value, color)



class ModernDataRow(tk.Frame):
    """Premium data row with modern styling and smooth layout."""

    def __init__(self, parent, label, initial="-", **kw):
        super().__init__(parent, bg=C_CARD, **kw)
        self.config(relief=tk.FLAT, highlightthickness=0)
        
        # Top accent line
        accent = tk.Frame(self, bg=C_CYAN, height=2)
        accent.pack(fill=tk.X)
        
        # Content frame with padding
        content = tk.Frame(self, bg=C_CARD)
        content.pack(fill=tk.X, padx=14, pady=10)
        
        # Label
        tk.Label(
            content, text=label.upper(),
            font=F_SMALL, bg=C_CARD, fg=C_TEXT_DIM,
            anchor="w", justify="left"
        ).pack(fill=tk.X, pady=(0, 5))
        
        # Value
        self._var = tk.StringVar(value=initial)
        self._lbl = tk.Label(
            content, textvariable=self._var,
            font=F_MONO_LG, bg=C_CARD, fg=C_CYAN,
            anchor="w", wraplength=320, justify="left"
        )
        self._lbl.pack(fill=tk.X)

    def set(self, value, color=None):
        self._var.set(value)
        if color:
            self._lbl.config(fg=color)
        else:
            self._lbl.config(fg=C_CYAN)


# Legacy alias
DataRow = ModernDataRow


class ModernSectionHeader(tk.Frame):
    """Premium section header with gradient accent."""

    def __init__(self, parent, text, **kw):
        super().__init__(parent, bg=C_SURFACE, height=50, **kw)
        self.pack_propagate(False)
        
        # Left accent gradient bar
        accent_bar = tk.Frame(self, bg=C_AMBER, width=4)
        accent_bar.pack(side=tk.LEFT, fill=tk.Y)
        
        # Content area
        content = tk.Frame(self, bg=C_SURFACE)
        content.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Header text with secondary accent
        header_frame = tk.Frame(content, bg=C_SURFACE)
        header_frame.pack(fill=tk.X, padx=12, pady=8)
        
        tk.Label(
            header_frame, text=f"> {text}",
            font=F_HEADING, bg=C_SURFACE, fg=C_AMBER,
            anchor="w"
        ).pack(fill=tk.X)
        
        # Bottom border
        tk.Frame(self, bg=C_BORDER, height=1).pack(
            side=tk.BOTTOM, fill=tk.X
        )


# Legacy alias
SectionHeader = ModernSectionHeader



# =============================================================================
# MAIN APPLICATION
# =============================================================================

class LPRSISApp:

    def __init__(self, root):
        self.root = root
        self.root.title("MY-LPR/SIS - Malaysian Plate Recognition System")
        self.root.configure(bg=C_BG)
        self.root.geometry("1480x820")
        self.root.minsize(1200, 700)

        setup_folders()

        # State
        self.selected_path    = None
        self.lpr_result       = None
        self.sis_result       = None
        self.plate_image_path = None
        self._image_paths     = []
        self._hover_index     = None
        self._processing      = False

        self._build_ui()
        self._load_image_list()

    # =========================================================================
    # UI BUILD
    # =========================================================================

    def _build_ui(self):
        self._build_topbar()
        # Premium gradient separator
        sep = tk.Frame(self.root, bg=C_PURPLE, height=3)
        sep.pack(fill=tk.X)
        
        body = tk.Frame(self.root, bg=C_BG)
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        self._build_left(body)
        self._build_center(body)
        self._build_right(body)

    # Top Bar with Premium Header
    def _build_topbar(self):
        bar = tk.Frame(self.root, bg="#0A1520", height=70)
        bar.pack(fill=tk.X)
        bar.pack_propagate(False)

        # Sleek left accent bar
        accent = tk.Frame(bar, bg=C_PURPLE, width=5)
        accent.pack(side=tk.LEFT, fill=tk.Y)

        # Main branding content
        content = tk.Frame(bar, bg="#0A1520")
        content.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=20, pady=12)
        
        # Title with modern styling
        title_frame = tk.Frame(content, bg="#0A1520")
        title_frame.pack(fill=tk.X)
        
        tk.Label(
            title_frame, text="MY-LPR/SIS",
            font=("Segoe UI", 18, "bold"), bg="#0A1520", fg=C_PURPLE
        ).pack(anchor="w", side=tk.LEFT)
        
        tk.Label(
            title_frame, text=" - Premium License Plate Recognition",
            font=("Segoe UI", 10), bg="#0A1520", fg="#7FA3BF"
        ).pack(anchor="w", side=tk.LEFT)
        
        # Status indicator on right
        status_frame = tk.Frame(bar, bg="#0A1520")
        status_frame.pack(side=tk.RIGHT, padx=20, pady=12)
        
        # Pulse dot indicator
        dot_frame = tk.Frame(status_frame, bg="#0A1520", width=12, height=12)
        dot_frame.pack(side=tk.LEFT, padx=(0, 8))
        self._status_dot_canvas = tk.Canvas(
            dot_frame, width=12, height=12, bg="#0A1520",
            highlightthickness=0, relief="flat"
        )
        self._status_dot_canvas.pack()
        self._status_dot = self._status_dot_canvas.create_oval(
            2, 2, 10, 10, fill=C_PURPLE, outline=C_PURPLE
        )
        
        self._status_txt = tk.StringVar(value="READY")
        tk.Label(
            status_frame, textvariable=self._status_txt,
            font=("Segoe UI", 11, "bold"), bg="#0A1520", fg="#E8F4F8"
        ).pack(side=tk.LEFT)

    # Left Panel - File Browser
    def _build_left(self, parent):
        frame = tk.Frame(
            parent, bg="#0D1B2A",
            width=260,
            highlightbackground=C_PURPLE,
            highlightthickness=1
        )
        frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        frame.pack_propagate(False)

        # Modern header
        header = tk.Frame(frame, bg=C_PURPLE, height=3)
        header.pack(fill=tk.X)
        
        title_frame = tk.Frame(frame, bg="#132F4C", height=45)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)
        
        tk.Label(
            title_frame, text="VEHICLE FILES",
            font=("Segoe UI", 10, "bold"), bg="#132F4C", fg=C_PURPLE,
            padx=14, pady=10
        ).pack(anchor="w")

        # Listbox with ultra-modern styling
        lf = tk.Frame(frame, bg="#0D1B2A")
        lf.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

        sb = tk.Scrollbar(
            lf, bg="#0D1B2A", troughcolor="#0D1B2A",
            relief="flat", width=6, activebackground=C_PURPLE
        )
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        self._listbox = tk.Listbox(
            lf,
            bg="#1A3A52", fg="#E8F4F8",
            selectbackground=C_PURPLE,
            selectforeground="#0D1B2A",
            font=("Segoe UI", 9),
            borderwidth=0, highlightthickness=0,
            activestyle="none", cursor="hand2",
            yscrollcommand=sb.set, relief="flat"
        )
        self._listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.config(command=self._listbox.yview)

        self._listbox.bind("<<ListboxSelect>>", self._on_select)
        self._listbox.bind("<Double-Button-1>",  self._on_double)
        self._listbox.bind("<Motion>", self._on_list_motion)
        self._listbox.bind("<Leave>", self._on_list_leave)

        # File count badge - sleek style
        self._count_var = tk.StringVar(value="0 files")
        badge_frame = tk.Frame(frame, bg="#132F4C", height=36)
        badge_frame.pack(fill=tk.X)
        badge_frame.pack_propagate(False)
        
        tk.Label(
            badge_frame, textvariable=self._count_var,
            font=("Segoe UI", 9, "bold"), bg="#132F4C", fg=C_PURPLE,
            padx=14, pady=8
        ).pack(anchor="w")

    # Center Panel - Image Display & Controls
    def _build_center(self, parent):
        frame = tk.Frame(
            parent, bg="#0D1B2A",
            highlightbackground=C_PURPLE,
            highlightthickness=1
        )
        frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        # Header bar - modern style
        header_bar = tk.Frame(frame, bg="#132F4C", height=50)
        header_bar.pack(fill=tk.X)
        header_bar.pack_propagate(False)
        
        content = tk.Frame(header_bar, bg="#132F4C")
        content.pack(fill=tk.BOTH, expand=True, padx=16, pady=10)
        
        tk.Label(
            content, text="FILE BROWSER",
            font=("Segoe UI", 10, "bold"), bg="#132F4C", fg=C_PURPLE
        ).pack(side=tk.LEFT, anchor="w")
        
        self._fname_var = tk.StringVar(value="none selected")
        tk.Label(
            content, textvariable=self._fname_var,
            font=("Segoe UI", 11, "bold"), bg="#132F4C", fg=C_PURPLE
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(20, 0))

        # Separator
        tk.Frame(frame, bg=C_PURPLE, height=1).pack(fill=tk.X)

        # Premium action buttons
        btn_row = tk.Frame(frame, bg="#0D1B2A", pady=14)
        btn_row.pack(fill=tk.X, padx=14)

        self._run_btn = ModernButton(
            btn_row, "RUN LPR + SIS",
            self._run_pipeline, style="primary",
            width=290, height=42
        )
        self._run_btn.pack(side=tk.LEFT, padx=(0, 10))

        self._save_btn = ModernButton(
            btn_row, "SAVE",
            self._save_result, style="success",
            width=140, height=42
        )
        self._save_btn.pack(side=tk.LEFT, padx=(0, 10))
        self._save_btn.config_state(False)

        self._clear_btn = ModernButton(
            btn_row, "RESET",
            self._clear, style="danger",
            width=105, height=42
        )
        self._clear_btn.pack(side=tk.LEFT)

        tk.Frame(frame, bg=C_PURPLE, height=1).pack(fill=tk.X)

        # Original image section
        orig_hdr = tk.Frame(frame, bg="#0D1B2A")
        orig_hdr.pack(fill=tk.X, padx=14, pady=(12, 6))
        tk.Label(
            orig_hdr, text="ORIGINAL VEHICLE",
            font=("Segoe UI", 9, "bold"), bg="#0D1B2A", fg="#B82D1B"
        ).pack(anchor="w")

        self._orig_lbl = tk.Label(
            frame, bg="#0D1B2A",
            text="Select a file",
            fg="#7FA3BF", font=("Segoe UI", 9),
            padx=14, pady=12
        )
        self._orig_lbl.pack(padx=8, pady=(0, 10), fill=tk.X)

        # Plate section separator
        tk.Frame(frame, bg=C_PURPLE, height=2).pack(fill=tk.X, padx=8, pady=8)
        
        plate_hdr = tk.Frame(frame, bg="#0D1B2A")
        plate_hdr.pack(fill=tk.X, padx=14, pady=(8, 6))
        tk.Label(
            plate_hdr, text="DETECTED PLATE",
            font=("Segoe UI", 9, "bold"), bg="#0D1B2A", fg="#B82D1B"
        ).pack(anchor="w")

        self._plate_lbl = tk.Label(
            frame, bg="#0D1B2A",
            text="-", fg="#7FA3BF", font=("Segoe UI", 9),
            padx=14, pady=10
        )
        self._plate_lbl.pack(padx=8, pady=(0, 12), fill=tk.X)

    # Right Panel - Results Display
    def _build_right(self, parent):
        frame = tk.Frame(
            parent, bg="#0D1B2A",
            width=450,
            highlightbackground="#A855FF",
            highlightthickness=1
        )
        frame.pack(side=tk.LEFT, fill=tk.Y)
        frame.pack_propagate(False)

        # Header
        header = tk.Frame(frame, bg="#A855FF", height=3)
        header.pack(fill=tk.X)
        
        title_frame = tk.Frame(frame, bg="#132F4C", height=45)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)
        
        tk.Label(
            title_frame, text="ANALYSIS RESULTS",
            font=("Segoe UI", 10, "bold"), bg="#132F4C", fg="#A855FF",
            padx=14, pady=10
        ).pack(anchor="w")

        # Scrollable results
        canvas = tk.Canvas(
            frame, bg="#0D1B2A",
            highlightthickness=0, relief="flat"
        )
        sb = tk.Scrollbar(
            frame, orient="vertical", command=canvas.yview,
            bg="#0D1B2A", troughcolor="#0D1B2A", width=6, relief="flat"
        )
        self._results_inner = tk.Frame(canvas, bg="#0D1B2A")
        self._results_inner.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        inner_window = canvas.create_window((0, 0), window=self._results_inner, anchor="nw")
        canvas.bind(
            "<Configure>",
            lambda e: (
                canvas.itemconfigure(inner_window, width=e.width),
                self._update_result_wraps(max(180, e.width - 46))
            )
        )
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        self._build_result_rows(self._results_inner)

    def _build_result_rows(self, p):
        # LPR Section
        self._build_section_header(p, "LPR", C_LPR_RED)

        self._row_detect = self._build_data_row(
            p, "PLATE STATUS", center=True,
            accent=C_LPR_RED, value_color=C_LPR_RED, row_bg=C_LPR_BG
        )
        self._row_detect._lbl.config(font=("Segoe UI", 13, "bold"), fg=C_LPR_RED)
        self._detect_var = self._row_detect._var
        self._detect_lbl = self._row_detect._lbl

        # Vehicle type - BIGGER
        self._row_vtype = self._build_data_row(
            p, "VEHICLE TYPE",
            accent=C_LPR_RED, value_color=C_LPR_RED, row_bg=C_LPR_BG
        )
        self._row_vtype._lbl.config(font=("Segoe UI", 14, "bold"), fg=C_LPR_RED)

        # SIS Section
        self._build_section_header(p, "SIS", C_SIS_BLUE)

        self._row_id_status = self._build_data_row(
            p, "STATUS", center=True,
            accent=C_SIS_BLUE, value_color=C_SIS_BLUE, row_bg=C_SIS_BG
        )
        self._row_id_status._lbl.config(font=("Segoe UI", 12, "bold"), fg=C_SIS_BLUE)
        self._id_status_var = self._row_id_status._var
        self._id_status_lbl = self._row_id_status._lbl

        self._row_ptype = self._build_data_row(
            p, "PLATE TYPE", accent=C_SIS_BLUE, value_color=C_SIS_BLUE, row_bg=C_SIS_BG
        )
        self._row_chars = self._build_data_row(
            p, "CHARACTERS", accent=C_SIS_BLUE, value_color=C_SIS_BLUE, row_bg=C_SIS_BG
        )
        self._row_seg = self._build_data_row(
            p, "SEGMENTATION", accent=C_SIS_BLUE, value_color=C_SIS_BLUE, row_bg=C_SIS_BG
        )

        # State Section
        self._build_section_header(p, "STATE", C_SIS_BLUE)

        self._row_state = self._build_data_row(
            p, "REGISTERED STATE", center=True,
            accent=C_SIS_BLUE, value_color=C_SIS_BLUE, row_bg=C_SIS_BG
        )
        self._row_state._lbl.config(font=("Segoe UI", 13, "bold"), fg=C_SIS_BLUE)
        self._state_var = self._row_state._var
        self._state_lbl = self._row_state._lbl

        self._build_section_header(p, "SAVED FILE", C_PURPLE)
        self._row_saved = self._build_data_row(
            p, "RECORD",
            center=True,
            accent=C_PURPLE,
            value_color=C_PURPLE,
            row_bg=C_RECORD_BG
        )
        self._row_saved._lbl.config(font=("Segoe UI", 10, "bold"), fg=C_PURPLE)
        self._save_status_var = self._row_saved._var
        self._save_status_lbl = self._row_saved._lbl
        self._save_status_var.set("Not saved yet")

    def _build_section_header(self, parent, text, color):
        """Build a sleek section header - centered, no separator."""
        header = tk.Frame(parent, bg=C_BG, height=32)
        header.pack(fill=tk.X, padx=10, pady=(10, 0))
        header.pack_propagate(False)
        
        tk.Label(
            header, text=text,
            font=("Segoe UI", 12, "bold"), bg=C_BG, fg=color,
            wraplength=360, justify="center"
        ).pack(anchor="center", padx=6, pady=6, fill=tk.X)

    def _build_data_row(self, parent, label, center=False,
                        accent=None, value_color=None, row_bg=None):
        """Build a modern data row with proper text display."""
        accent = accent or C_CYAN
        value_color = value_color or C_CYAN
        row_bg = row_bg or "#1A3A52"
        label_color = _lerp_color(value_color, C_TEXT_DIM, 0.38)
        card = tk.Frame(parent, bg=C_BG)
        card.pack(fill=tk.X, padx=10, pady=(4, 0))
        
        tk.Frame(card, bg=accent, height=2).pack(fill=tk.X)
        
        inner = tk.Frame(card, bg=row_bg)
        inner.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
        
        tk.Label(
            inner, text=label,
            font=("Segoe UI", 8, "bold"), bg=row_bg, fg=label_color,
            wraplength=380, justify="center" if center else "left"
        ).pack(anchor="center" if center else "w", pady=(0, 4), fill=tk.X)
        
        var = tk.StringVar(value="-")
        lbl = tk.Label(
            inner, textvariable=var,
            font=("Segoe UI", 11, "bold"), bg=row_bg, fg=value_color,
            wraplength=380, justify="center" if center else "left"
        )
        lbl._default_fg = value_color  # type: ignore[attr-defined]
        lbl.pack(anchor="center" if center else "w", fill=tk.X)
        
        row_obj = _DataRowInternal(var, lbl, self._set_data_row)
        if not hasattr(self, "_result_value_labels"):
            self._result_value_labels = []
        self._result_value_labels.append(lbl)
        return row_obj
    
    def _set_data_row(self, lbl, var, value, color=None):
        var.set(value)
        if color:
            lbl.config(fg=color)
        else:
            lbl.config(fg=getattr(lbl, "_default_fg", C_CYAN))

    def _update_result_wraps(self, width):
        for attr in ("_detect_lbl", "_state_lbl", "_save_status_lbl"):
            if hasattr(self, attr):
                getattr(self, attr).config(wraplength=width)
        for lbl in getattr(self, "_result_value_labels", []):
            lbl.config(wraplength=width)

    # =========================================================================
    # IMAGE LIST MANAGEMENT
    # =========================================================================

    def _load_image_list(self):
        self._listbox.delete(0, tk.END)
        self._image_paths = []
        self._hover_index = None

        if not os.path.isdir(IMAGE_FOLDER):
            os.makedirs(IMAGE_FOLDER)

        files = sorted(f for f in os.listdir(IMAGE_FOLDER)
                       if f.lower().endswith(VALID_EXTENSIONS))

        for f in files:
            self._listbox.insert(tk.END, f"  {f}")
            self._image_paths.append(os.path.join(IMAGE_FOLDER, f))

        n = len(files)
        self._count_var.set(f"{n} file{'s' if n != 1 else ''}")

    def _on_select(self, _=None):
        if self._processing:
            return
        sel = self._listbox.curselection()
        if not sel or sel[0] >= len(self._image_paths):
            return
        self._preview_index(sel[0])

    def _on_list_motion(self, event):
        if self._processing:
            return
        if not self._image_paths:
            return
        index = self._listbox.nearest(event.y)
        if index < 0 or index >= len(self._image_paths):
            return
        bbox = self._listbox.bbox(index)
        if bbox is None:
            return
        _, y, _, h = bbox
        if not y <= event.y <= y + h:
            return
        if index == self._hover_index:
            return
        self._hover_index = index
        self._listbox.selection_clear(0, tk.END)
        self._listbox.selection_set(index)
        self._listbox.activate(index)
        self._preview_index(index)

    def _on_list_leave(self, _=None):
        self._hover_index = None

    def _preview_index(self, index):
        if index < 0 or index >= len(self._image_paths):
            return
        self._load_preview(self._image_paths[index])

    def _on_double(self, _=None):
        self._on_select()
        if self.selected_path:
            self._run_pipeline()

    # -----------------------------------------------------------------------------
    # IMAGE DISPLAY
    # -----------------------------------------------------------------------------

    def _load_preview(self, path):
        if self._processing:
            return
        self.selected_path = path
        fname = os.path.basename(path)
        self._fname_var.set(fname)
        self._reset_results()
        img = cv2.imread(path)
        if img is not None:
            self._show(self._orig_lbl, img, max_w=760, max_h=420, upscale=True)
        self._set_status("READY", C_AMBER)

    def _show(self, label, bgr, max_w, max_h, upscale=False):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(max_w / max(w, 1), max_h / max(h, 1))
        if not upscale:
            scale = min(scale, 1.0)
        nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        rgb = cv2.resize(rgb, (nw, nh), interpolation=interp)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        label.config(image=photo, text="")
        label.image = photo

    # -----------------------------------------------------------------------------
    # PIPELINE
    # -----------------------------------------------------------------------------

    def _run_pipeline(self):
        if not self.selected_path:
            messagebox.showwarning("No Image", "Select an image first.")
            return
        self._run_btn.config_state(False)
        self._save_btn.config_state(False)
        self._processing = True
        self._set_status("PROCESSING", C_ORANGE)
        self._reset_results()
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            self.root.after(0, lambda: self._set_status("LPR RUNNING", C_ORANGE))
            lpr = detect_plate(self.selected_path)
            self.lpr_result = lpr

            if not lpr.get("success"):
                self.root.after(0, self._fail_lpr)
                return

            import tempfile
            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            cv2.imwrite(tmp.name, lpr["plate"])
            self.plate_image_path = tmp.name

            self.root.after(0, lambda: self._set_status("SIS RUNNING", C_ORANGE))
            sis = process_plate_sis(self.plate_image_path)
            self.sis_result = sis

            self.root.after(0, lambda: self._done(lpr, sis))

        except Exception as e:
            self.root.after(0, lambda: self._error(str(e)))

    def _fail_lpr(self):
        self._detect_var.set("NO PLATE DETECTED")
        self._detect_lbl.config(fg=C_RED)
        self._set_status("NO PLATE FOUND", C_RED)
        self._run_btn.config_state(True)
        self._processing = False

    def _done(self, lpr, sis):
        debug_img = lpr.get("debug")
        if debug_img is not None:
            self._show(self._orig_lbl, debug_img, max_w=780, max_h=430, upscale=True)

        # Show plate - BIGGER
        self._show(self._plate_lbl, lpr["plate"], max_w=620, max_h=160, upscale=True)

        # LPR rows
        self._detect_var.set("PLATE DETECTED")
        self._detect_lbl.config(fg=C_LPR_RED)
        vtype = lpr.get("vehicle_type_guess", "unknown").title()
        self._row_vtype.set(vtype)

        # SIS rows
        if sis:
            self._id_status_var.set("IDENTIFIED")
            self._id_status_lbl.config(fg=C_SIS_BLUE)
            
            pt = sis.get("plate_type", "-").replace("_", " ").title()
            self._row_ptype.set(pt)
            self._row_chars.set(sis.get("extracted_char") or "(none detected)")
            self._row_seg.set(sis.get("plate_segment")   or "(none)")

            state = sis.get("plate_state", "Unknown")
            self._state_var.set(state)
            self._state_lbl.config(fg=C_SIS_BLUE)
        else:
            self._id_status_var.set("IDENTIFICATION FAILED")
            self._id_status_lbl.config(fg=C_RED)
            self._state_var.set("SIS ERROR")
            self._state_lbl.config(fg=C_SIS_BLUE)

        self._save_btn.config_state(True)
        self._run_btn.config_state(True)
        self._processing = False
        self._set_status("COMPLETE", C_GREEN)

    def _error(self, msg):
        self._set_status("ERROR", C_RED)
        self._run_btn.config_state(True)
        self._processing = False
        messagebox.showerror("Error", msg)

    # -----------------------------------------------------------------------------
    # SAVE
    # -----------------------------------------------------------------------------

    def _save_result(self):
        if not self.lpr_result or not self.sis_result:
            messagebox.showwarning("Nothing to save", "Run analysis first.")
            return
        try:
            rec = save_trusted_record(
                source_image_path=self.selected_path,
                plate_image=self.lpr_result["plate"],
                vehicle_type=self.lpr_result.get("vehicle_type_guess", "unknown")
            )
            update_sis_record(
                vehicle_num    = rec["v_num"],
                plate_type     = self.sis_result.get("plate_type", ""),
                extracted_char = self.sis_result.get("extracted_char", ""),
                plate_segment  = self.sis_result.get("plate_segment", ""),
                plate_state    = self.sis_result.get("plate_state", "")
            )
            self._save_btn.config_state(False)
            messagebox.showinfo(
                "Saved Successfully",
                f"Vehicle: {rec['v_num']}\n"
                f"State: {self.sis_result.get('plate_state', '-')}\n"
                f"Type: {rec['v_type']}"
            )
            self._save_status_var.set(f"Saved: {rec['v_num']}")
            self._save_status_lbl.config(fg=C_PURPLE)
            self._set_status(f"SAVED AS {rec['v_num']}", C_GREEN)
        except Exception as e:
            messagebox.showerror("Save Error", str(e))

    # -----------------------------------------------------------------------------
    # =========================================================================
    # HELPERS
    # =========================================================================

    def _reset_results(self):
        self.lpr_result       = None
        self.sis_result       = None
        self.plate_image_path = None

        self._detect_var.set("-")
        self._detect_lbl.config(fg=C_TEXT_DIM)
        self._id_status_var.set("-")
        self._id_status_lbl.config(fg=C_TEXT_DIM)
        self._row_vtype.set("-")
        self._row_ptype.set("-")
        self._row_chars.set("-")
        self._row_seg.set("-")
        self._state_var.set("-")
        self._state_lbl.config(fg=C_TEXT_DIM)
        self._save_status_var.set("Not saved yet")
        self._save_status_lbl.config(fg=C_PURPLE)
        self._save_btn.config_state(False)
        self._plate_lbl.config(image="", text="-")
        self._plate_lbl.image = None  # type: ignore

    def _clear(self):
        self.selected_path = None
        self._fname_var.set("none selected")
        self._orig_lbl.config(
            image="",
            text="Select a file from the panel on the left",
            fg=C_TEXT_DIM
        )
        self._orig_lbl.image = None  # type: ignore
        self._listbox.selection_clear(0, tk.END)
        self._reset_results()
        self._set_status("STANDBY", C_AMBER)

    def _set_status(self, text, color=C_AMBER):
        self._status_txt.set(text)
        dot_color = color
        upper = text.upper()
        if "LPR" in upper:
            dot_color = C_LPR_RED
        elif "SIS" in upper:
            dot_color = C_SIS_BLUE
        elif "COMPLETE" in upper or "SAVED" in upper:
            dot_color = C_GREEN
        elif "READY" in upper or "STANDBY" in upper:
            dot_color = C_PURPLE
        if hasattr(self, "_status_dot_canvas"):
            self._status_dot_canvas.itemconfig(
                self._status_dot, fill=dot_color, outline=dot_color
            )


# =============================================================================
# APPLICATION ENTRY POINT
# =============================================================================

def run_gui():
    try:
        from PIL import Image  # noqa
    except ImportError:
        print("ERROR: pip install Pillow")
        return

    root = tk.Tk()
    root.resizable(True, True)
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    root.geometry(f"1380x780+{(sw-1380)//2}+{(sh-780)//2}")

    LPRSISApp(root)
    root.mainloop()


if __name__ == "__main__":
    run_gui()

