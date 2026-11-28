"""Mobile-first Hebrew photo editing studio shared by all inference backends."""
import random
import time
import uuid

import gradio as gr

from common.jobs import JobStore, QueueFull
from common.imgcodec import normalize_input
from PIL import Image

MAX_SEED = 2**31 - 1
MAX_IMAGES_IN = 3
JOB_TTL_SECONDS = 3600
POLL_INTERVAL_SECONDS = 2.0

CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important;}
#studio {gap: 20px; --studio-accent: #14b8a6;}
#studio .studio-kicker {font-size: 11px; font-weight: 700; letter-spacing: .15em; text-transform: uppercase; color: var(--studio-accent);}
#studio-header {border-bottom: 1px solid var(--border-color-primary);}
#studio-header h1 span {color: var(--studio-accent);}
#studio .studio-caption {opacity: .75; font-size: 13px;}
#studio .block {border-radius: 14px;}
#studio .studio-section h3 {font-size: 16px; margin: 2px 0;}
#studio .studio-section p {font-size: 12px; margin: 0; opacity: .7;}
#studio button {transition: transform 120ms ease, opacity 120ms ease;}
#studio button:active:not(:disabled) {transform: scale(.98);}
#studio button:focus-visible {outline: 2px solid var(--studio-accent); outline-offset: 2px;}
#studio #comparison-card {border-radius: 18px; padding: 14px; border: 1px solid var(--border-color-primary);}
#studio #result-gallery {border: 1px solid var(--border-color-primary);}
@media (prefers-reduced-motion: reduce) {#studio button {transition: none;}}
#studio-header {direction: rtl; text-align: right; padding: 16px 4px 8px;}
#studio-header h1 {font-size: clamp(25px, 4vw, 36px); line-height: 1.2; margin: 0 0 8px; letter-spacing: -.025em;}
#studio-header p {margin: 0; opacity: .8; font-size: 14px;}
#studio .hebrew {direction: rtl; text-align: right;}
#studio input, #studio textarea, #studio select {font-size: 16px !important;}
#edit-prompt textarea {direction: auto; text-align: start; min-height: 94px; line-height: 1.55;}
#edit-button {min-height: 52px; font-size: 17px; font-weight: 650; border-radius: 15px;}
#studio button {min-height: 44px;}
#editor-card, #result-card {padding: 18px !important; border-radius: 22px !important; gap: 12px; border: 1px solid var(--border-color-primary);}
#status-panel {min-height: 28px; direction: rtl; text-align: right;}
#result-gallery {min-height: 260px;}
#result-gallery img {object-fit: contain;}
#result-actions {gap: 8px;}
@media (max-width: 720px) {
  .gradio-container {padding: 8px !important;}
  #studio {gap: 12px;}
  #editor-card, #result-card {padding: 10px !important;}
  #studio-header {padding-top: 10px;}
  #result-gallery {min-height: 240px; height: clamp(260px, 57vh, 460px) !important;}
  #studio #result-actions {flex-wrap: wrap;}
  #studio #result-actions > * {min-width: 130px !important;}
}
"""

TEMPLATES = {
    "ריאליזם צילומי": "Make this look like a natural photograph with realistic materials, fine texture, consistent shadows, reflections and perspective. Preserve the original subject and composition. Avoid artificial smoothing or exaggerated sharpening.",
    "תאורה טבעית": "Adjust the lighting to soft, natural daylight while preserving the composition and details.",
    "החלפת רקע": "Replace the background with [describe background]. Keep the main subject and perspective unchanged.",
    "שיפור תמונה": "Improve color balance, natural textures and clarity while preserving the original details.",
    "הסרת אובייקט": "Remove [describe object] and naturally reconstruct the background. Keep the rest unchanged.",
}


def _to_pil_list(gallery):
    images = []
    for item in gallery or []:
        image = item[0] if isinstance(item, (tuple, list)) and item else item
        if image is not None:
            images.append(image)
    return images[:MAX_IMAGES_IN]


def build_ui(edit_fn, subtitle: str = "") -> gr.Blocks:
    jobs = JobStore(ttl=JOB_TTL_SECONDS)

    def _worker(job_id, images, prompt, negative_prompt, seed,
                true_cfg_scale, num_inference_steps, num_images):
        started = time.monotonic()
        jobs.set(job_id, source=images[0], steps=num_inference_steps, cfg=true_cfg_scale, output_count=num_images)
        outputs = edit_fn(
            images=images, prompt=prompt, negative_prompt=negative_prompt,
            seed=seed, true_cfg_scale=true_cfg_scale,
            num_inference_steps=num_inference_steps, num_images=num_images,
        )
        if not outputs:
            raise RuntimeError("The model returned no images.")
        jobs.set(job_id, status="done", images=outputs, seed=seed,
                 elapsed_seconds=round(time.monotonic() - started, 1), error=None)

    def submit(previous_job, gallery, prompt, negative_prompt, seed,
               randomize_seed, true_cfg_scale, num_inference_steps, num_images):
        existing = jobs.get(previous_job, include_images=False)
        if existing and existing.get("status") in ("queued", "running"):
            raise gr.Error("כבר יש עריכה פעילה. המתן לתוצאה לפני יצירה נוספת.")
        images = _to_pil_list(gallery)
        if not images:
            raise gr.Error("יש להעלות לפחות תמונה אחת.")
        if not prompt or not prompt.strip():
            raise gr.Error("יש לתאר את השינוי המבוקש.")
        if len(prompt) > 4000 or len(negative_prompt or "") > 4000:
            raise gr.Error("הוראת העריכה ארוכה מדי.")
        if randomize_seed:
            seed = random.randint(0, MAX_SEED)
        try:
            images = [normalize_input(img) for img in images]
        except (ValueError, OSError) as exc:
            raise gr.Error("לא ניתן לקרוא את התמונה. נסה קובץ אחר.") from exc
        job_id = uuid.uuid4().hex
        try:
            jobs.submit(job_id, int(seed), _worker, images, prompt.strip(),
                        (negative_prompt or "").strip() or " ", int(seed),
                        float(true_cfg_scale), int(num_inference_steps), int(num_images))
        except QueueFull as exc:
            raise gr.Error("התור מלא כרגע. נסה שוב לאחר סיום עריכה.") from exc
        return (job_id, gr.Timer(value=POLL_INTERVAL_SECONDS, active=True),
                "**העריכה נשלחה.** אפשר לחזור למסך כל עוד המשימה נשמרת בשרת.",
                None, gr.update(interactive=False, value="העריכה מתבצעת…"),
                gr.update(choices=[], value=None, interactive=False),
                gr.update(interactive=False), gr.update(interactive=False),
                gr.update(visible=False), "")

    def _render(job_id, *, on_load=False):
        keep = gr.update()
        stop = gr.Timer(value=POLL_INTERVAL_SECONDS, active=False)
        ready = gr.update(interactive=True, value="ערוך תמונה")
        off = gr.update(interactive=False)
        empty = gr.update(choices=[], value=None, interactive=False)
        # result, seed, timer, status, run, selection, continue, compare, metadata
        if not job_id:
            return keep, keep, stop, "מוכן לעריכה.", ready, empty, off, off, ""
        job = jobs.get(job_id)
        if job is None:
            return keep, keep, stop, "התוצאה אינה זמינה יותר. אפשר להתחיל עריכה חדשה.", ready, empty, off, off, ""
        state = job.get("status")
        if state in ("queued", "running"):
            seconds = max(0, int(time.time() - job.get("updated", time.time())))
            note = "**ממתין בתור**" if state == "queued" else f"**מעבד את התמונה** · {seconds} שניות"
            return keep, keep, gr.Timer(value=POLL_INTERVAL_SECONDS, active=True), note, gr.update(interactive=False, value="העריכה מתבצעת…"), keep, off, off, keep
        if state != "done" or not job.get("images"):
            return keep, keep, stop, "העריכה לא הושלמה. אפשר לנסות שוב. לא נשלחה עריכה נוספת אוטומטית.", ready, empty, off, off, ""
        images = job["images"]
        choices = [(f"תוצאה {i+1}", str(i)) for i in range(len(images))]
        dims = " · ".join(f"{img.width}×{img.height}" for img in images)
        elapsed = job.get("elapsed_seconds")
        metadata = f"{dims} · PNG · Seed {job.get('seed', '')}"
        if job.get("steps") is not None:
            metadata += f" · {job['steps']} steps · CFG {job['cfg']:g}"
        if elapsed is not None:
            metadata += f" | {elapsed:g}s"
        note = "**התוצאה שוחזרה.**" if on_load else "**העריכה הושלמה.**"
        return (images, job.get("seed", keep), stop, note, ready,
                gr.update(choices=choices, value="0", interactive=True),
                gr.update(interactive=True), gr.update(interactive=bool(job.get("source_file"))), metadata)

    def poll(job_id):
        return _render(job_id)

    def reattach(job_id):
        return _render(job_id, on_load=True)

    def selected_image(job_id, selection, include_source=False):
        job = jobs.get(job_id, include_source=include_source)
        if not job or job.get("status") != "done" or not job.get("images"):
            raise gr.Error("התוצאה אינה זמינה יותר.")
        try:
            index = int(selection)
            if not 0 <= index < len(job["images"]):
                raise ValueError()
        except (ValueError, TypeError):
            raise gr.Error("יש לבחור תמונה מתוך התוצאות.")
        return job, job["images"][index]

    def reuse(job_id, selection):
        _, image = selected_image(job_id, selection)
        return [image], "", True, gr.update(visible=False), "התוצאה נטענה כתמונת מקור. כתוב הוראת עריכה חדשה."

    def compare(job_id, selection):
        job, image = selected_image(job_id, selection, include_source=True)
        if job.get("source") is None:
            raise gr.Error("תמונת המקור של העריכה אינה זמינה.")
        return job["source"], image, gr.update(visible=True)

    def compare_slider(job_id, selection):
        job, image = selected_image(job_id, selection, include_source=True)
        source = job.get("source")
        if source is None:
            raise gr.Error("תמונת המקור אינה זמינה.")
        # No stretch or cropping. Different aspect ratios are compared side by side.
        if abs(source.width / source.height - image.width / image.height) > .01:
            return gr.update(value=None, visible=False), gr.update(visible=True), source, image
        # Resample only the comparison preview; downloads stay untouched.
        preview = source.resize(image.size, Image.Resampling.LANCZOS) if source.size != image.size else source
        return gr.update(value=(preview, image), visible=True), gr.update(visible=False), source, image

    def gallery_selection(evt: gr.SelectData):
        if isinstance(evt.index, int) and evt.index >= 0:
            return str(evt.index)
        return gr.update()

    def select_template(template):
        return TEMPLATES.get(template, "")

    def new_edit(job_id):
        existing = jobs.get(job_id, include_images=False)
        if existing and existing.get("status") in ("queued", "running"):
            raise gr.Error("יש להמתין לסיום העריכה הפעילה.")
        return ("", [], "", None, gr.update(choices=[], value=None, interactive=False),
                gr.update(interactive=False), gr.update(interactive=False),
                gr.update(visible=False), "מוכן לעריכה חדשה.", "",
                gr.Timer(value=POLL_INTERVAL_SECONDS, active=False),
                gr.update(interactive=True, value="ערוך תמונה"))

    with gr.Blocks(title="Qwen | Photo Studio", theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"), css=CSS) as demo:
        job_state = gr.BrowserState("", storage_key="qwen_image_edit_rapid_job")
        poll_timer = gr.Timer(POLL_INTERVAL_SECONDS, active=False)
        with gr.Column(elem_id="studio"):
            gr.HTML('<header id="studio-header"><div class="studio-kicker">QWEN / EDIT</div><h1>Photo <span>Studio</span></h1><p>עריכה טבעית. שליטה מלאה בתוצאה.</p></header>')
            with gr.Row():
                with gr.Column(scale=1, min_width=320, elem_id="editor-card", variant="panel"):
                    gr.Markdown("### 01 · תמונות מקור\nבחר תמונה ראשית ועד שתי תמונות ייחוס.", elem_classes=["hebrew", "studio-section"])
                    input_gallery = gr.Gallery(label="העלה עד 3 תמונות", type="pil", columns=3,
                                               rows=1, height=205, interactive=True, format="png")
                    gr.Markdown("### 02 · הוראת עריכה\nתאר שינוי מדויק, והשאר את כל השאר כפי שהוא.", elem_classes=["hebrew", "studio-section"])
                    prompt = gr.Textbox(label="הוראת עריכה", show_label=False,
                                        placeholder="תאר מה לשנות ומה להשאיר כמו במקור. אפשר באנגלית.",
                                        lines=3, elem_id="edit-prompt")
                    templates = gr.Dropdown(choices=list(TEMPLATES), value=None,
                                            label="תבניות מהירות (מחליפות את ההוראה)", interactive=True)
                    run_button = gr.Button("ערוך תמונה", variant="primary", elem_id="edit-button")
                    gr.Markdown("תמונה אחת · 4 צעדים · ללא יצירה אוטומטית. יותר צעדים אינם בהכרח איכותיים יותר במודל הזה.", elem_classes="hebrew")
                    with gr.Accordion("הגדרות מתקדמות", open=False):
                        num_inference_steps = gr.Slider(1, 28, value=4, step=1,
                            label="צעדי עיבוד (מומלץ להתחיל ב-4)")
                        num_images = gr.Slider(1, 4, value=1, step=1, label="מספר תוצאות")
                        true_cfg_scale = gr.Slider(1.0, 10.0, value=1.0, step=0.1, label="CFG")
                        negative_prompt = gr.Textbox(label="מה לא לכלול (רק כאשר CFG גדול מ-1)", lines=2)
                        seed = gr.Slider(0, MAX_SEED, step=1, value=0, label="Seed")
                        randomize_seed = gr.Checkbox(label="Seed אקראי בכל עריכה", value=True)
                with gr.Column(scale=1, min_width=320, elem_id="result-card", variant="panel"):
                    gr.Markdown("### 03 · התוצאה\nפתח את התמונה, בדוק פרטים והמשך לערוך.", elem_classes=["hebrew", "studio-section"])
                    status = gr.Markdown("מוכן לעריכה.", elem_id="status-panel")
                    result = gr.Gallery(label="תוצאה · ניתן לפתוח ולהוריד", columns=1,
                                        height=460, format="png", object_fit="contain",
                                        elem_id="result-gallery", interactive=False, preview=True,
                                        selected_index=0, show_download_button=True)
                    metadata = gr.Markdown("")
                    with gr.Accordion("בדיקת ריאליזם", open=False):
                        gr.Markdown("השווה למקור: פרטים ומרקמים טבעיים, תאורה וצללים עקביים, פרופורציות ופרספקטיבה, דיוק בהוראה ושימור אזורים שלא התבקשו להשתנות. אין דירוג מלאכותי אוטומטי של איכות.", elem_classes="hebrew")
                    selection = gr.Dropdown(choices=[], value=None, label="בחירת תוצאה", interactive=False)
                    with gr.Row(elem_id="result-actions"):
                        reuse_button = gr.Button("המשך לערוך", interactive=False)
                        compare_button = gr.Button("לפני / אחרי", interactive=False)
                    reset_button = gr.Button("עריכה חדשה", variant="secondary")
            with gr.Column(visible=False, elem_id="comparison-card") as comparison:
                gr.Markdown("### השוואה למקור\nגרור את המחוון. כאשר יחס הממדים שונה, התמונות מוצגות זו לצד זו.", elem_classes="hebrew")
                slider = gr.ImageSlider(label="מקור / תוצאה", interactive=False, type="pil", height=440)
                with gr.Row(visible=False) as side_by_side:
                    before = gr.Image(label="לפני", interactive=False, format="png", height=340)
                    after = gr.Image(label="אחרי", interactive=False, format="png", height=340)
                close_compare = gr.Button("סגור השוואה", variant="secondary")
            if subtitle:
                gr.Markdown(subtitle)

        inputs = [job_state, input_gallery, prompt, negative_prompt, seed,
                  randomize_seed, true_cfg_scale, num_inference_steps, num_images]
        submit_outputs = [job_state, poll_timer, status, result, run_button, selection,
                          reuse_button, compare_button, comparison, metadata]
        render_outputs = [result, seed, poll_timer, status, run_button, selection,
                          reuse_button, compare_button, metadata]
        templates.input(fn=select_template, inputs=[templates], outputs=[prompt], queue=False)
        run_button.click(fn=submit, inputs=inputs, outputs=submit_outputs,
                         concurrency_id="submit", concurrency_limit=1, trigger_mode="once")
        poll_timer.tick(fn=poll, inputs=[job_state], outputs=render_outputs,
                        show_progress="hidden", trigger_mode="once")
        demo.load(fn=reattach, inputs=[job_state], outputs=render_outputs, show_progress="hidden")
        reuse_button.click(fn=reuse, inputs=[job_state, selection],
                           outputs=[input_gallery, prompt, randomize_seed, comparison, status])
        result.select(fn=gallery_selection, inputs=None, outputs=[selection], queue=False)
        compare_button.click(fn=compare, inputs=[job_state, selection], outputs=[before, after, comparison]).then(
            fn=compare_slider, inputs=[job_state, selection], outputs=[slider, side_by_side, before, after])
        close_compare.click(fn=lambda: gr.update(visible=False), outputs=[comparison], queue=False)
        reset_button.click(fn=new_edit, inputs=[job_state],
                           outputs=[job_state, input_gallery, prompt, result, selection,
                                    reuse_button, compare_button, comparison, status, metadata,
                                    poll_timer, run_button])

    demo.queue(max_size=32, default_concurrency_limit=4)
    return demo
