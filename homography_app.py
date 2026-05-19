"""Interactive homography demo: stitch images into a meme template."""
import os
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
from PIL import Image, ImageTk

TEMPLATE_PATH = "assets/Theyre-The-Same-Picture.jpg"

TEMPLATE_MAX_DIM = 600
TEMPLATE_PADDING = 180
SOURCE_MAX_DIM = 340
SOURCE_PADDING = 60

CORNER_LABELS = ["TL", "TR", "BR", "BL"]
POINT_RADIUS = 6
PICK_RADIUS = 14  # canvas pixels: max distance to grab an existing point

MAG_SIZE = 220
MAG_ZOOM = 5  # 1 image pixel → MAG_ZOOM magnifier pixels
MAG_BG = (30, 30, 30)

HISTORY_LIMIT = 20


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    return f"#{r:02x}{g:02x}{b:02x}"


class CornerCanvas:
    """A Tk canvas displaying an image with 4 click/drag corner points.

    Points are stored in the image's own coordinate system. The canvas has a
    padded margin around the image so points can be placed outside its bounds.
    """

    def __init__(
        self,
        parent: tk.Misc,
        app: "HomographyApp",
        title: str,
        max_dim: int,
        pad: int,
        bg_color: tuple[int, int, int],
    ) -> None:
        self.app = app
        self.max_dim = max_dim
        self.pad = pad
        self.bg_color = bg_color
        self.canvas_w = max_dim + 2 * pad
        self.canvas_h = max_dim + 2 * pad

        self.frame = tk.Frame(parent)
        tk.Label(self.frame, text=title, font=("Arial", 11, "bold")).pack(anchor="w")
        self.canvas = tk.Canvas(
            self.frame,
            width=self.canvas_w,
            height=self.canvas_h,
            bg=rgb_to_hex(bg_color),
            highlightthickness=0,
        )
        self.canvas.pack()

        self.image: np.ndarray | None = None
        self.display_scale = 1.0
        self.display_w = max_dim
        self.display_h = max_dim
        self.off_x = pad
        self.off_y = pad
        self.points: list[tuple[float, float]] = []
        self.dragging_idx: int | None = None
        self._extended: np.ndarray | None = None
        self._tkimg: ImageTk.PhotoImage | None = None

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Leave>", lambda _e: self.app.magnifier.set_idle())

    # ----- image / points -----
    def set_image(self, img: np.ndarray | None) -> None:
        self.image = img
        if img is not None:
            h, w = img.shape[:2]
            self.display_scale = min(self.max_dim / w, self.max_dim / h, 1.0)
            self.display_w = int(round(w * self.display_scale))
            self.display_h = int(round(h * self.display_scale))
        else:
            self.display_scale = 1.0
            self.display_w = self.max_dim
            self.display_h = self.max_dim
        self.off_x = self.pad + (self.max_dim - self.display_w) // 2
        self.off_y = self.pad + (self.max_dim - self.display_h) // 2
        self._rebuild_extended()
        self.refresh()

    def set_points(self, points: list[tuple[float, float]]) -> None:
        self.points = list(points)
        self.refresh()

    def redraw_after_image_change(self) -> None:
        """Call after mutating self.image in place."""
        self._rebuild_extended()
        self.refresh()

    # ----- coord helpers -----
    def canvas_to_image(self, cx: float, cy: float) -> tuple[float, float]:
        return (cx - self.off_x) / self.display_scale, (cy - self.off_y) / self.display_scale

    def image_to_canvas(self, ix: float, iy: float) -> tuple[float, float]:
        return ix * self.display_scale + self.off_x, iy * self.display_scale + self.off_y

    def find_point(self, cx: float, cy: float, radius: float = PICK_RADIUS) -> int | None:
        best_i, best_d2 = None, radius * radius
        for i, (ix, iy) in enumerate(self.points):
            px, py = self.image_to_canvas(ix, iy)
            d2 = (cx - px) ** 2 + (cy - py) ** 2
            if d2 <= best_d2:
                best_i, best_d2 = i, d2
        return best_i

    def _rebuild_extended(self) -> None:
        ext_w = int(np.ceil(self.canvas_w / self.display_scale))
        ext_h = int(np.ceil(self.canvas_h / self.display_scale))
        ext = np.full((ext_h, ext_w, 3), self.bg_color, dtype=np.uint8)
        if self.image is not None:
            h, w = self.image.shape[:2]
            ox = int(round(self.off_x / self.display_scale))
            oy = int(round(self.off_y / self.display_scale))
            ext[oy : oy + h, ox : ox + w] = self.image
        self._extended = ext

    # ----- events -----
    def on_press(self, event) -> None:
        idx = self.find_point(event.x, event.y)
        if idx is not None:
            self.dragging_idx = idx
            self.refresh()
            return
        if self.image is None:
            self.app.notify_empty_click(self)
            return
        self.app.on_canvas_click(self, event)

    def on_drag(self, event) -> None:
        if self.dragging_idx is None:
            self.app.magnifier.update_from_canvas(self, event.x, event.y)
            return
        self.points[self.dragging_idx] = self.canvas_to_image(event.x, event.y)
        self.refresh()
        self.app.magnifier.update_from_canvas(self, event.x, event.y)

    def on_release(self, _event) -> None:
        if self.dragging_idx is not None:
            self.dragging_idx = None
            self.refresh()
            self.app.on_canvas_release(self)

    def on_motion(self, event) -> None:
        self.app.magnifier.update_from_canvas(self, event.x, event.y)

    # ----- rendering -----
    def refresh(self) -> None:
        self.canvas.delete("all")
        if self.image is not None:
            pil = Image.fromarray(self.image).resize(
                (self.display_w, self.display_h), Image.LANCZOS
            )
            self._tkimg = ImageTk.PhotoImage(pil)
            self.canvas.create_image(self.off_x, self.off_y, anchor="nw", image=self._tkimg)
            self.canvas.create_rectangle(
                self.off_x,
                self.off_y,
                self.off_x + self.display_w,
                self.off_y + self.display_h,
                outline="#888",
                width=1,
            )
        else:
            self.canvas.create_text(
                self.canvas_w / 2,
                self.canvas_h / 2,
                text="(no image loaded)",
                fill="#666",
                font=("Arial", 11),
            )

        if len(self.points) >= 2:
            cpts = [self.image_to_canvas(*p) for p in self.points]
            closed = len(self.points) == 4
            seq = cpts + ([cpts[0]] if closed else [])
            flat = [c for p in seq for c in p]
            self.canvas.create_line(*flat, fill="#00e676", width=2)
        for i, (ix, iy) in enumerate(self.points):
            cx, cy = self.image_to_canvas(ix, iy)
            r = POINT_RADIUS
            fill = "#ffd54f" if i == self.dragging_idx else "#ff3b3b"
            self.canvas.create_oval(
                cx - r, cy - r, cx + r, cy + r, fill=fill, outline="white", width=1
            )
            self.canvas.create_text(
                cx + 8,
                cy - 12,
                text=CORNER_LABELS[i],
                fill="#ffeb3b",
                anchor="nw",
                font=("Arial", 10, "bold"),
            )


class Magnifier:
    def __init__(self, parent: tk.Misc) -> None:
        self.canvas = tk.Canvas(
            parent,
            width=MAG_SIZE,
            height=MAG_SIZE,
            bg=rgb_to_hex(MAG_BG),
            highlightthickness=1,
            highlightbackground="#444",
        )
        self._img: ImageTk.PhotoImage | None = None
        self.set_idle()

    def pack(self, **kw) -> None:
        self.canvas.pack(**kw)

    def set_idle(self) -> None:
        self.canvas.delete("all")
        self.canvas.create_text(
            MAG_SIZE / 2,
            MAG_SIZE / 2,
            text="(move cursor over a canvas)",
            fill="#888",
            font=("Arial", 9),
        )

    def update_from_canvas(self, source: CornerCanvas, cx: float, cy: float) -> None:
        ext = source._extended
        if ext is None:
            return
        scale = source.display_scale
        ex = cx / scale
        ey = cy / scale
        half = MAG_SIZE / (2 * MAG_ZOOM)
        side = int(np.ceil(2 * half))
        x0 = int(np.floor(ex - half))
        y0 = int(np.floor(ey - half))
        x1, y1 = x0 + side, y0 + side
        eh, ew = ext.shape[:2]
        crop = np.full((side, side, 3), source.bg_color, dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(ew, x1), min(eh, y1)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = ext[sy0:sy1, sx0:sx1]
        pil = Image.fromarray(crop).resize((MAG_SIZE, MAG_SIZE), Image.NEAREST)
        self._img = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._img)
        c = MAG_SIZE / 2
        self.canvas.create_line(0, c, MAG_SIZE, c, fill="#00e676")
        self.canvas.create_line(c, 0, c, MAG_SIZE, fill="#00e676")
        self.canvas.create_oval(c - 14, c - 14, c + 14, c + 14, outline="#00e676", width=1)
        self.canvas.create_oval(c - 2, c - 2, c + 2, c + 2, fill="#ff3b3b", outline="")
        if source.image is not None:
            ix, iy = source.canvas_to_image(cx, cy)
            self.canvas.create_text(
                4,
                MAG_SIZE - 4,
                text=f"({ix:.0f}, {iy:.0f})",
                anchor="sw",
                fill="#ffeb3b",
                font=("Courier", 9, "bold"),
            )


class HomographyApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Homography Stitcher")

        template_bgr = cv2.imread(TEMPLATE_PATH)
        if template_bgr is None:
            raise RuntimeError(f"Could not load template at {TEMPLATE_PATH}")
        self.original_template = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2RGB)

        self.last_H: np.ndarray | None = None
        self.template_history: list[tuple[np.ndarray, np.ndarray | None]] = []
        self.source_path: str | None = None

        self._build_ui()

        self.tpl_canvas.set_image(self.original_template.copy())
        self._update_default_status()

    # ----- UI -----
    def _build_ui(self) -> None:
        self.tpl_canvas = CornerCanvas(
            self.root,
            self,
            "Template — click 4 destination corners",
            TEMPLATE_MAX_DIM,
            TEMPLATE_PADDING,
            MAG_BG,
        )
        self.tpl_canvas.frame.grid(row=0, column=0, padx=10, pady=10, sticky="n")

        self.src_canvas = CornerCanvas(
            self.root,
            self,
            "Source — drag 4 corners of region to use",
            SOURCE_MAX_DIM,
            SOURCE_PADDING,
            MAG_BG,
        )
        self.src_canvas.frame.grid(row=0, column=1, padx=10, pady=10, sticky="n")

        right = tk.Frame(self.root)
        right.grid(row=0, column=2, padx=10, pady=10, sticky="n")

        tk.Label(right, text="Magnifier", font=("Arial", 10, "bold")).pack(anchor="w")
        self.magnifier = Magnifier(right)
        self.magnifier.pack(anchor="w")

        btns = tk.Frame(right)
        btns.pack(fill="x", pady=(10, 0))
        tk.Button(btns, text="Load image to stitch…", command=self.load_source).pack(fill="x", pady=2)
        tk.Button(btns, text="Undo", command=self.undo).pack(fill="x", pady=2)
        tk.Button(btns, text="Clear template points", command=self.clear_tpl_points).pack(
            fill="x", pady=2
        )
        tk.Button(btns, text="Reset source corners", command=self.reset_src_points).pack(
            fill="x", pady=2
        )
        self.stitch_btn = tk.Button(
            btns, text="Stitch (apply homography)", command=self.do_stitch, state="disabled"
        )
        self.stitch_btn.pack(fill="x", pady=2)
        tk.Button(btns, text="Reset template", command=self.reset_template).pack(fill="x", pady=2)
        tk.Button(btns, text="Save result…", command=self.save_result).pack(fill="x", pady=2)

        tk.Label(right, text="Status", font=("Arial", 10, "bold")).pack(anchor="w", pady=(12, 0))
        self.status = tk.Label(right, text="", wraplength=280, justify="left")
        self.status.pack(fill="x")

        tk.Label(right, text="Source image", font=("Arial", 10, "bold")).pack(
            anchor="w", pady=(10, 0)
        )
        self.source_info = tk.Label(right, text="(none)", justify="left", anchor="w")
        self.source_info.pack(fill="x")

        tk.Label(right, text="Latest homography H", font=("Arial", 10, "bold")).pack(
            anchor="w", pady=(10, 0)
        )
        self.matrix_label = tk.Label(
            right, text="—", font=("Courier", 10), justify="left", anchor="w"
        )
        self.matrix_label.pack(fill="x")

        hint = (
            "Source corners default to the image\n"
            "edges; drag them to mark a warped\n"
            "rectangle inside the image.\n\n"
            "Click 4 template corners in order\n"
            "TL → TR → BR → BL. Off-template\n"
            "clicks are allowed (dark margin).\n\n"
            "Drag any placed point to refine.\n"
            "Undo removes the last template point\n"
            "(or the last stitch if none placed)."
        )
        tk.Label(right, text=hint, fg="#666", justify="left", wraplength=280).pack(
            anchor="w", pady=(10, 0)
        )

    # ----- CornerCanvas callbacks -----
    def notify_empty_click(self, canvas: CornerCanvas) -> None:
        if canvas is self.src_canvas:
            self.status.config(text="Load an image first.")

    def on_canvas_click(self, canvas: CornerCanvas, event) -> None:
        if canvas is self.tpl_canvas:
            if len(canvas.points) >= 4:
                return
            canvas.points.append(canvas.canvas_to_image(event.x, event.y))
            canvas.dragging_idx = len(canvas.points) - 1
            canvas.refresh()
            self._refresh_stitch_button()
            self._update_default_status()
        else:
            # Source canvas always has 4 points by default — clicks just pick / drag.
            pass

    def on_canvas_release(self, canvas: CornerCanvas) -> None:
        self._refresh_stitch_button()
        self._update_default_status()

    # ----- buttons -----
    def load_source(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose image to stitch",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            self.status.config(text=f"Could not load image:\n{path}")
            return
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self.source_path = path
        h, w = img.shape[:2]
        self.source_info.config(text=f"{os.path.basename(path)}\n{w} × {h} px")
        self.src_canvas.set_image(img)
        self._set_default_src_points()
        self._refresh_stitch_button()
        self._update_default_status()

    def _set_default_src_points(self) -> None:
        if self.src_canvas.image is None:
            return
        h, w = self.src_canvas.image.shape[:2]
        self.src_canvas.set_points(
            [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
        )

    def reset_src_points(self) -> None:
        if self.src_canvas.image is None:
            self.status.config(text="No source image loaded.")
            return
        self._set_default_src_points()
        self.status.config(text="Source corners reset to image edges.")

    def undo(self) -> None:
        if self.tpl_canvas.points:
            removed = self.tpl_canvas.points.pop()
            self.tpl_canvas.refresh()
            self._refresh_stitch_button()
            n = len(self.tpl_canvas.points)
            self.status.config(
                text=f"Removed template {CORNER_LABELS[n]} at "
                f"({removed[0]:.1f}, {removed[1]:.1f})."
            )
            return
        if self.template_history:
            template, prev_H = self.template_history.pop()
            self.tpl_canvas.set_image(template)
            self.last_H = prev_H
            self._update_matrix_display(prev_H)
            self.status.config(text="Undid last stitch.")
            return
        self.status.config(text="Nothing to undo.")

    def clear_tpl_points(self) -> None:
        if not self.tpl_canvas.points:
            return
        self.tpl_canvas.set_points([])
        self._refresh_stitch_button()
        self.status.config(text="Template points cleared.")

    def reset_template(self) -> None:
        self.tpl_canvas.set_image(self.original_template.copy())
        self.tpl_canvas.set_points([])
        self.last_H = None
        self.template_history.clear()
        self._update_matrix_display(None)
        self._refresh_stitch_button()
        self.status.config(text="Template reset.")

    def save_result(self) -> None:
        if self.tpl_canvas.image is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
        )
        if not path:
            return
        bgr = cv2.cvtColor(self.tpl_canvas.image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, bgr)
        self.status.config(text=f"Saved to {path}")

    def do_stitch(self) -> None:
        if self.src_canvas.image is None:
            return
        if len(self.src_canvas.points) != 4 or len(self.tpl_canvas.points) != 4:
            return
        src_pts = np.float32(self.src_canvas.points)
        dst_pts = np.float32(self.tpl_canvas.points)
        H = cv2.getPerspectiveTransform(src_pts, dst_pts)

        # Snapshot for undo (deep copy of template).
        self.template_history.append((self.tpl_canvas.image.copy(), self.last_H))
        if len(self.template_history) > HISTORY_LIMIT:
            self.template_history.pop(0)

        th, tw = self.tpl_canvas.image.shape[:2]
        warped = cv2.warpPerspective(
            self.src_canvas.image, H, (tw, th), flags=cv2.INTER_LINEAR
        )
        # Composite only where the template quad covers — this crops the source
        # to whatever the user marked, since H maps the source quad onto it.
        tpl_mask = np.zeros((th, tw), dtype=np.uint8)
        poly = np.array([np.int32(np.rint(self.tpl_canvas.points))])
        cv2.fillPoly(tpl_mask, poly, 255)
        sel = tpl_mask > 0
        self.tpl_canvas.image[sel] = warped[sel]
        self.tpl_canvas.redraw_after_image_change()

        self.last_H = H
        self._update_matrix_display(H)
        self.tpl_canvas.set_points([])
        self._refresh_stitch_button()
        self.status.config(
            text="Stitched. Place new template corners to stitch again, "
            "or load another image."
        )

    # ----- helpers -----
    def _refresh_stitch_button(self) -> None:
        ready = (
            self.src_canvas.image is not None
            and len(self.src_canvas.points) == 4
            and len(self.tpl_canvas.points) == 4
        )
        self.stitch_btn.config(state="normal" if ready else "disabled")

    def _update_default_status(self) -> None:
        if self.src_canvas.image is None:
            self.status.config(text="Load an image to begin.")
            return
        n = len(self.tpl_canvas.points)
        if n == 0:
            self.status.config(
                text="Click 4 corners on the template (TL → TR → BR → BL). "
                "Adjust source corners on the right if the image is pre-warped."
            )
        elif n < 4:
            self.status.config(
                text=f"Template: {n}/4. Next: {CORNER_LABELS[n]}. "
                "Drag any point to adjust."
            )
        else:
            self.status.config(
                text="All 4 template points placed. "
                "Drag to refine, then press Stitch."
            )

    def _update_matrix_display(self, H: np.ndarray | None) -> None:
        if H is None:
            self.matrix_label.config(text="—")
            return
        lines = ["  ".join(f"{v: 10.4f}" for v in row) for row in H]
        self.matrix_label.config(text="\n".join(lines))


def main() -> None:
    root = tk.Tk()
    HomographyApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
