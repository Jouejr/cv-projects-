"""Small web demo: upload a photo, get the scan.  Run: python app.py"""
import cv2
import gradio as gr

from scanner.pipeline import scan


def run(photo_rgb, mode, paper):
    if photo_rgb is None:
        return None, None, "Upload a photo first."
    bgr = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2BGR)
    res = scan(bgr, mode=mode, paper=paper)
    overlay = cv2.cvtColor(res.debug["overlay"], cv2.COLOR_BGR2RGB)
    out = res.scan if res.scan.ndim == 2 else cv2.cvtColor(res.scan, cv2.COLOR_BGR2RGB)
    msg = {"contour": "Page found from its contour.",
           "hough": "Page found from Hough-line intersections (fallback).",
           "none": "No page found - kept the full photo. Try a darker background."}[res.method]
    return overlay, out, msg


demo = gr.Interface(
    fn=run,
    inputs=[gr.Image(label="Phone photo"),
            gr.Radio(["color", "gray", "bw"], value="color", label="Output"),
            gr.Radio(["auto", "a4", "id"], value="auto", label="Paper")],
    outputs=[gr.Image(label="Detected corners"), gr.Image(label="Scan"), gr.Textbox(label="Status")],
    title="Automatic Document & ID Scanner",
    description="Canny -> contour / Hough corners -> RANSAC line refinement -> homography -> warp -> enhance",
)

if __name__ == "__main__":
    demo.launch()
