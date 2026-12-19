"""Run the project engine through a local-only, terminal-launched GUI.

    python gui_app.py
"""
from __future__ import annotations
import os
from pathlib import Path

import gradio as gr
from gui_core import load_config, run_analysis

ROOT = Path(__file__).resolve().parent
CONFIG = load_config()
TITLE = CONFIG["title"]
CSS = """
.gradio-container {max-width: 1330px !important; margin: auto !important;}
#hero {background: linear-gradient(110deg,#102b47,#154d69); padding:22px 26px;
  border-radius:14px; color:white; margin-bottom:16px;}
#hero h1, #hero p {color:white !important; margin:0 0 8px;}
"""


def make_app():
    with gr.Blocks(title=TITLE) as app:
        gr.Markdown(f"# {TITLE}\n{CONFIG['subtitle']}", elem_id="hero")
        with gr.Row():
            with gr.Column(scale=1, min_width=310):
                gr.Markdown("### Run the engine")
                gr.Markdown(CONFIG.get("focus", "Recalculate project outputs and inspect the results."))
                if CONFIG.get("date"):
                    date_input = gr.Textbox(label="Review as-of (YYYY-MM-DD)", value=CONFIG["date"])
                else:
                    date_input = gr.Textbox(value="", visible=False, label="Review date")
                widgets=[]
                for spec in CONFIG.get("parameters", []):
                    kwargs={"label":spec.get("label",spec["name"]), "info":spec.get("help")}
                    if spec["type"] in ("integer", "float"):
                        component = gr.Number(value=spec["default"],precision=0 if spec["type"]=="integer" else None,**kwargs)
                    else:
                        component = gr.Textbox(value=str(spec["default"]),**kwargs)
                    widgets.append(component)
                go = gr.Button("▶ Run analysis", variant="primary", size="lg")
                status = gr.Markdown("**Ready.** The calculations start when you click Run analysis.")
                if CONFIG.get("note"):
                    gr.Markdown("**Important:** " + CONFIG["note"])
            with gr.Column(scale=2, min_width=430):
                console = gr.Textbox(label="Engine console (real execution)",lines=13,
                                     max_lines=19,interactive=False,buttons=["copy"])
        with gr.Tab("Results"):
            primary = gr.Dataframe(label="Primary output · latest 500 records",interactive=False,
                                   wrap=True,max_height=420)
            secondary = gr.Dataframe(label="Controls / summary",interactive=False,
                                     wrap=True,max_height=300)
        with gr.Tab("Charts"):
            gallery = gr.Gallery(label="Generated / reference charts",columns=2,
                                 height=460,object_fit="contain",preview=True)
        with gr.Tab("Downloads"):
            downloads = gr.File(label="Project exports",file_count="multiple",interactive=False)
        with gr.Tab("Report / methodology"):
            report = gr.Markdown("Run the analysis to load the report.")
        def execute(date_value,*values):
            params={spec["name"]:v for spec,v in zip(CONFIG.get("parameters",[]),values)}
            return run_analysis(CONFIG,date_value,ROOT,params)
        go.click(fn=execute,inputs=[date_input]+widgets,
                 outputs=[status,console,primary,secondary,gallery,downloads,report],
                 concurrency_limit=1)
    return app


def main():
    app=make_app()
    app.launch(server_name="127.0.0.1",share=False,
               inbrowser=os.getenv("GUI_NO_BROWSER", "0") != "1",
               show_error=True,theme=gr.themes.Soft(),css=CSS)


if __name__ == "__main__":
    main()
